"""Cache frozen DINO observations from independently recorded transitions."""
import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from integrations.dino_wm import DinoWM


MODEL_IDENTITY_FIELDS = (
    "checkpoint_sha256", "encoder_sha256", "source_revision", "dino_revision",
    "frameskip", "num_hist", "image_size",
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_identity(metadata):
    """Identity of the learned representation; execution device is not identity."""
    result = {}
    for field in MODEL_IDENTITY_FIELDS:
        value = metadata.get(field)
        if field.endswith("sha256") or field.endswith("revision"):
            length = 64 if field.endswith("sha256") else 40
            if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{length}}}", value) is None:
                raise ValueError(f"missing or invalid model identity: {field}")
        elif not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"missing or invalid model identity: {field}")
        result[field] = value
    return result


def require_same_model(left, right):
    left_id, right_id = model_identity(left), model_identity(right)
    differences = [field for field in MODEL_IDENTITY_FIELDS if left_id[field] != right_id[field]]
    # Older caches lack file hashes, but their pinned source revisions remain
    # mandatory. Compare detailed hashes whenever both sides recorded them.
    if "source_files_sha256" in left and "source_files_sha256" in right:
        if left["source_files_sha256"] != right["source_files_sha256"]:
            differences.append("source_files_sha256")
    if differences:
        raise ValueError("cache/runtime model identity mismatch: " + ", ".join(differences))


def validate_manifest(manifest, *, schema, split=None, allow_legacy_completion=False):
    if manifest.get("schema") != schema:
        raise ValueError(f"expected manifest schema {schema}")
    if manifest.get("complete") is not True:
        if not (allow_legacy_completion and "complete" not in manifest):
            raise ValueError("manifest is incomplete or lacks explicit completion")
    if manifest.get("split") not in {"train", "validation", "calibration", "development"}:
        raise ValueError("test or unknown data cannot enter adaptation caches")
    if split is not None and manifest["split"] != split:
        raise ValueError(f"expected {split} cache")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds
    ) or len(set(seeds)) != len(seeds):
        raise ValueError("manifest seeds must be nonempty, unique nonnegative integers")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != len(seeds):
        raise ValueError("manifest episode count does not cover all declared seeds")
    episode_seeds, files = [], []
    for item in episodes:
        if not isinstance(item, dict) or not isinstance(item.get("seed"), int) or isinstance(item["seed"], bool):
            raise ValueError("invalid episode seed")
        episode_seeds.append(item["seed"])
        filename = item.get("file")
        if not isinstance(filename, str) or not filename.endswith(".npz") or Path(filename).name != filename:
            raise ValueError("episode file must be a local npz basename")
        files.append(filename)
        if not isinstance(item.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError("invalid episode SHA256")
    if len(set(episode_seeds)) != len(episode_seeds) or set(episode_seeds) != set(seeds):
        raise ValueError("episode seeds duplicate or differ from declared seeds")
    if len(set(files)) != len(files):
        raise ValueError("episode filenames must be unique")
    if schema == "dino_observation_cache_v1":
        model_identity(manifest.get("base", {}))
        if not re.fullmatch("[0-9a-f]{64}", str(manifest.get("source_manifest_sha256", ""))):
            raise ValueError("cache must identify its source manifest SHA256")
    return manifest


def checked_episode_path(directory, item):
    directory = Path(directory).resolve()
    path = directory / item["file"]
    if path.resolve().parent != directory:
        raise ValueError("episode file escapes its data directory")
    if sha256_file(path) != item["sha256"]:
        raise ValueError("episode hash mismatch")
    return path


def validate_episode_identity(data, item, split):
    if data["seed"].shape != () or data["seed"].dtype.kind not in "iu" or int(data["seed"]) != item["seed"]:
        raise ValueError("episode payload seed differs from manifest")
    if data["split"].shape != () or str(data["split"]) != split:
        raise ValueError("episode payload split differs from manifest")


def validate_raw_episode(raw, item, manifest):
    validate_episode_identity(raw, item, manifest["split"])
    stride = manifest.get("frameskip")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("invalid data frameskip")
    if raw["frameskip"].shape != () or int(raw["frameskip"]) != stride:
        raise ValueError("episode frameskip differs from manifest")
    n = len(raw["applied_action"])
    if n < 1 or item.get("transitions") != n:
        raise ValueError("episode transition count differs from manifest")
    rgb = raw["rgb"]
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[0] != n or rgb.shape[-1] != 3 or rgb.shape[1] != rgb.shape[2]:
        raise ValueError("RGB must be square uint8 transition frames")
    if raw["next_rgb"].shape != rgb.shape or raw["next_rgb"].dtype != np.uint8:
        raise ValueError("next RGB shape/dtype mismatch")
    for key in ("proprio", "next_proprio"):
        if raw[key].shape != (n, 4) or not np.isfinite(raw[key]).all():
            raise ValueError("invalid proprioception array")
    if raw["applied_action"].shape != (n, stride, 2) or not np.isfinite(raw["applied_action"]).all():
        raise ValueError("invalid applied action array")
    if raw["exogenous_transition"].shape != (n,) or raw["exogenous_transition"].dtype != np.bool_:
        raise ValueError("invalid external transition mask")
    if not (np.array_equal(raw["next_rgb"][:-1], rgb[1:]) and
            np.array_equal(raw["next_proprio"][:-1], raw["proprio"][1:])):
        raise ValueError("episode has a discontinuity between recorded transitions")


def validate_cached_episode(data, item, manifest):
    validate_episode_identity(data, item, manifest["split"])
    stride = manifest["base"]["frameskip"]
    n = len(data["actions"])
    if n < 1 or item.get("frames") != n + 1:
        raise ValueError("cached frame count differs from manifest")
    patches = (manifest["base"]["image_size"] // 16) ** 2
    shapes = {"visual": (n+1, patches, 384), "proprio": (n+1, 10), "actions": (n, stride, 2)}
    for key, shape in shapes.items():
        if data[key].shape != shape or data[key].dtype.kind != "f" or not np.isfinite(data[key]).all():
            raise ValueError(f"invalid cached {key} shape, dtype or values")
    if data["external"].shape != (n,) or data["external"].dtype != np.bool_:
        raise ValueError("invalid cached external transition mask")


def verify_existing_cache(source_dir, cache_dir):
    """Upgrade completion only after a full CPU-only audit of legacy caches."""
    source_dir, cache_dir = Path(source_dir), Path(cache_dir)
    source_path, cache_path = source_dir / "manifest.json", cache_dir / "manifest.json"
    source = validate_manifest(json.loads(source_path.read_text()), schema="pusht_macro_transitions_v1")
    cache = validate_manifest(json.loads(cache_path.read_text()), schema="dino_observation_cache_v1",
                              split=source["split"], allow_legacy_completion=True)
    if cache["source_manifest_sha256"] != sha256_file(source_path) or set(cache["seeds"]) != set(source["seeds"]):
        raise ValueError("existing cache does not identify this complete source dataset")
    if cache["base"]["frameskip"] != source["frameskip"]:
        raise ValueError("existing cache/source frameskip mismatch")
    source_entries = {item["seed"]: item for item in source["episodes"]}
    for item in cache["episodes"]:
        original = source_entries[item["seed"]]
        with np.load(checked_episode_path(source_dir, original), allow_pickle=False) as raw, \
                np.load(checked_episode_path(cache_dir, item), allow_pickle=False) as encoded:
            validate_raw_episode(raw, original, source)
            validate_cached_episode(encoded, item, cache)
            if not (np.array_equal(raw["applied_action"], encoded["actions"]) and
                    np.array_equal(raw["exogenous_transition"], encoded["external"])):
                raise ValueError("existing cache actions/mask differ from source")
    cache["complete"] = True
    cache["completion_audit"] = {"method": "all source/cache hashes, seeds, counts, shapes and action/mask equality",
                                 "reencoded": False, "script_sha256": sha256_file(__file__)}
    temporary = cache_path.with_suffix(".json.verified")
    temporary.write_text(json.dumps(cache, indent=2, allow_nan=False) + "\n")
    temporary.replace(cache_path)
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--verify-existing", action="store_true", help="CPU-only complete audit of an existing cache; does not reencode")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.verify_existing:
        verified = verify_existing_cache(args.data, args.out)
        print(json.dumps({"complete": verified["complete"], "episodes_verified": len(verified["episodes"])}))
        return
    source_path = args.data / "manifest.json"
    source = validate_manifest(json.loads(source_path.read_text()), schema="pusht_macro_transitions_v1")
    source_hash = sha256_file(source_path)
    # Reject interrupted or corrupt input before allocating a model/device.
    for entry in source["episodes"]:
        with np.load(checked_episode_path(args.data, entry), allow_pickle=False) as raw:
            validate_raw_episode(raw, entry, source)
    wm = DinoWM(device=args.device)
    if source["frameskip"] != wm.frameskip:
        raise ValueError("dataset temporal stride differs from checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    manifest = {"schema": "dino_observation_cache_v1", "complete": False, "split": source["split"],
                "seeds": source["seeds"], "base": wm.metadata,
                "software": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__},
                "source_manifest_sha256": source_hash,
                "episodes": []}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for entry in source["episodes"]:
        raw_path = checked_episode_path(args.data, entry)
        with np.load(raw_path, allow_pickle=False) as raw:
            validate_raw_episode(raw, entry, source)
            rgb = np.concatenate([raw["rgb"], raw["next_rgb"][-1:]])
            proprio = np.concatenate([raw["proprio"], raw["next_proprio"][-1:]])
            encoded = {"visual": [], "proprio": []}
            for begin in range(0, len(rgb), args.batch_size):
                latent = wm.encode_obs(rgb[begin:begin+args.batch_size], proprio[begin:begin+args.batch_size])
                for key, value in latent.items():
                    encoded[key].append(value[:, 0].cpu().numpy().astype(np.float16))
            target = args.out / entry["file"]
            np.savez_compressed(target, **{k: np.concatenate(v) for k, v in encoded.items()},
                                actions=raw["applied_action"], external=raw["exogenous_transition"],
                                seed=raw["seed"], split=raw["split"])
        result = {"file": target.name, "seed": entry["seed"], "frames": len(rgb),
                  "source_episode_sha256": entry["sha256"],
                  "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        with np.load(target, allow_pickle=False) as cached:
            validate_cached_episode(cached, result, manifest)
        manifest["episodes"].append(result)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    manifest["elapsed_s"] = perf_counter() - started
    if sha256_file(source_path) != source_hash:
        raise ValueError("source manifest changed during caching")
    manifest["complete"] = True
    validate_manifest(manifest, schema="dino_observation_cache_v1")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"elapsed_s": manifest["elapsed_s"], "episodes": len(manifest["episodes"])}))


if __name__ == "__main__":
    main()
