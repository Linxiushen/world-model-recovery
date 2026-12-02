"""Development probes on real upstream PushT frames and executed actions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import resource
from pathlib import Path
from time import perf_counter

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import torch
from PIL import Image

from .adapter import DinoWM


def _env_class(source: Path):
    spec = importlib.util.spec_from_file_location("dino_pusht_probe", source / "env/pusht/pusht_env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PushTEnv


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _reset(env, seed, state=None):
    env.seed(seed)
    env.reset_to_state = state
    return env.reset()


def _execute(env, action_chunks):
    obs = None
    for action in action_chunks.reshape(-1, 2):
        obs, _, _, info = env.step(action)
    return obs, np.array(info["state"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path(".cache/dino_wm/smoke"))
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    # Keep this smoke an explicit reference to the original attention path.
    # The optional SDPA implementation has its own parity/performance probe.
    adapter = DinoWM(device=args.device, attention_backend="upstream")
    load_seconds = perf_counter() - started
    Environment = _env_class(adapter.source_dir)
    env = Environment(with_velocity=True, with_target=True, relative=True, action_scale=100)
    # These are development probes, not a claim about the upstream training split.
    seeds = list(range(41700, 41700 + args.seeds))
    actions = np.random.default_rng(417).normal(0, 0.2, (args.seeds, 2, adapter.frameskip, 2)).astype(np.float32)
    rows = []
    planning = []
    parity_max_abs = 0.0
    encode_times, prediction_times = [], []
    try:
        for index, seed in enumerate(seeds):
            initial, state = _reset(env, seed)
            actual, _ = _execute(env, actions[index])
            with torch.inference_mode():
                _sync(adapter.device)
                before = perf_counter()
                latent = adapter.encode_obs(initial)
                _sync(adapter.device)
                encode_times.append(perf_counter() - before)
                target = adapter.encode_obs(actual)
                controls = np.stack([actions[index], actions[(index + 1) % len(actions)],
                                     np.zeros_like(actions[index])])
                _sync(adapter.device)
                before = perf_counter()
                predicted = adapter.predict_from_latents(latent, controls)
                _sync(adapter.device)
                prediction_times.append(perf_counter() - before)
                visual_errors = (predicted["visual"][:, -1:] - target["visual"]).square().mean((1, 2, 3))
                proprio_errors = (predicted["proprio"][:, -1:] - target["proprio"]).square().mean((1, 2))
                if index == 0:
                    direct, _ = adapter.model.rollout(adapter.preprocess(initial), adapter.action_chunks(controls[:1]))
                    parity_max_abs = max(float((direct[key] - predicted[key][:1]).abs().max().cpu())
                                         for key in direct)
                    assert parity_max_abs < 5e-5, parity_max_abs
                    decoded = adapter.decode_latents(predicted)
                    images = [initial["visual"], actual["visual"], decoded[0, -1], decoded[1, -1]]
                    Image.fromarray(np.concatenate(images, axis=1)).save(args.out / "initial_actual_predicted_shuffled.png")
                rows.append({
                    "seed": seed,
                    "visual_mse": dict(zip(("matched", "shuffled", "zero"), visual_errors.cpu().tolist())),
                    "proprio_mse": dict(zip(("matched", "shuffled", "zero"), proprio_errors.cpu().tolist())),
                    "prediction_difference_matched_shuffled": float(
                        (predicted["visual"][0, -1] - predicted["visual"][1, -1]).square().mean().cpu()),
                })
            print(json.dumps(rows[-1]), flush=True)

        # A small action-ranking smoke: generated reachable goals, with eight
        # candidates. The first candidate defines the goal but is not given to
        # the model as a label. This is deliberately not a benchmark claim.
        for index in range(min(3, len(seeds))):
            seed = seeds[index] + 100
            initial, state = _reset(env, seed)
            candidate_actions = np.random.default_rng(seed).normal(0, .2, (8, 2, adapter.frameskip, 2)).astype(np.float32)
            goal, goal_state = _execute(env, candidate_actions[0])
            with torch.inference_mode():
                latent = adapter.encode_obs(initial)
                goal_latent = adapter.encode_obs(goal)
                predicted = adapter.predict_from_latents(latent, candidate_actions)
                costs = adapter.goal_cost(predicted, goal_latent).cpu().numpy()
            selected = int(np.argmin(costs))
            actual_distances = []
            for candidate in candidate_actions:
                _reset(env, seed, state)
                observed, observed_state = _execute(env, candidate)
                actual_distances.append(float(np.linalg.norm(observed_state[:4] - goal_state[:4])))
            planning.append({"seed": seed, "selected": selected, "known_goal_candidate": 0,
                             "predicted_cost": costs.tolist(), "actual_xy_distance": actual_distances,
                             "selected_actual_xy_distance": actual_distances[selected]})
            print(json.dumps(planning[-1]), flush=True)
    finally:
        env.close()
    report = {
        "scope": "development probe; nonstandard random-action reachable goals; no published benchmark reproduction claim",
        "model": adapter.metadata,
        "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "load_seconds": load_seconds,
        "cached_rollout_vs_upstream_max_abs": parity_max_abs,
        "encode_seconds_median_after_first": float(np.median(encode_times[1:] or encode_times)),
        "three_candidates_two_chunks_predict_seconds_median_after_first": float(np.median(prediction_times[1:] or prediction_times)),
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mps_allocated_bytes": torch.mps.current_allocated_memory() if adapter.device.type == "mps" else None,
        "mean_visual_mse": {control: float(np.mean([row["visual_mse"][control] for row in rows]))
                            for control in ("matched", "shuffled", "zero")},
        "mean_proprio_embedding_mse": {control: float(np.mean([row["proprio_mse"][control] for row in rows]))
                                      for control in ("matched", "shuffled", "zero")},
        "visual_matched_beats_shuffled_count": sum(row["visual_mse"]["matched"] < row["visual_mse"]["shuffled"]
                                                  for row in rows),
        "proprio_matched_beats_shuffled_count": sum(row["proprio_mse"]["matched"] < row["proprio_mse"]["shuffled"]
                                                  for row in rows),
        "episodes": rows,
        "planning_probes": planning,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("episodes", "planning_probes")}, indent=2))


if __name__ == "__main__":
    main()
