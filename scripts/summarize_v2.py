"""Summarize complete paired v2 runs, retaining raw outcomes and uncertainty."""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from wm_recovery.provenance import (checked_model_identity, resolve_freeze_path,
    resolve_project_path, sha256, validate_adapter_inference)
from wm_recovery.provenance_v2 import (FINAL_SEEDS_V2, verify_frozen_run_v2,
    verify_frozen_runtime_v2)


CONDITIONS = ("clean", "block_shift", "camera_shift")
LABELS = {"clean": "正常场景", "block_shift": "物体位移", "camera_shift": "画面偏移"}


def load_run(directory, *, root=None):
    directory = Path(directory)
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    config = json.loads((directory / "config.json").read_text())
    args = config["args"]
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines() if line.strip()]
    if config.get("complete") is not True or not rows:
        raise ValueError(f"incomplete run: {directory}")
    manifest_path = resolve_project_path(args["tasks"], root) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("complete") is not True or sha256(manifest_path) != config.get("task_manifest_sha256"):
        raise ValueError("task manifest is incomplete or changed")
    declared = manifest.get("seeds", [])
    if (not declared or any(type(seed) is not int or seed < 0 for seed in declared)
            or len(declared) != len(set(declared))):
        raise ValueError("invalid task manifest seed panel")
    selected = args.get("seeds", "")
    seeds = [int(seed) for seed in selected.split(",")] if selected else declared
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(declared):
        raise ValueError("requested seed panel differs from task manifest")
    conditions = args["conditions"]
    if (not conditions or len(set(conditions)) != len(conditions)
            or not set(conditions) <= set(CONDITIONS)):
        raise ValueError("invalid run conditions")
    keys = [(row["condition"], row["seed"]) for row in rows]
    expected = {(condition, seed) for condition in conditions for seed in seeds}
    if (len(keys) != len(set(keys)) or set(keys) != expected
            or len(rows) != config.get("episodes_expected") or len(rows) != len(expected)):
        raise ValueError("incomplete or duplicate condition/seed matrix")
    for row in rows:
        if type(row.get("success")) is not bool:
            raise ValueError("success must be boolean")
        if (row.get("policy") != args["policy"] or row.get("model_seed") != args.get("model_seed")
                or row.get("split") != manifest["split"] or row.get("success_metric") != "dino_pose_goal"):
            raise ValueError("episode policy/model_seed/split/success_metric differs from run contract")
        if (type(row.get("steps")) is not int or not 0 < row["steps"] <= args["horizon"]
                or type(row.get("model_rollouts")) is not int or row["model_rollouts"] < 0):
            raise ValueError("invalid episode step or model rollout count")
        for key in ("final_position_error", "final_angle_error", "planning_time_s"):
            value = row.get(key)
            if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
                raise ValueError("invalid episode metric: " + key)
    checked_model_identity(config["base"])
    if manifest["split"] == "final_v2":
        if declared != FINAL_SEEDS_V2 or seeds != FINAL_SEEDS_V2:
            raise ValueError("final_v2 summary requires the complete untouched 30-task panel")
        runtime_args = dict(args)
        for key in ("adapter", "calibration"):
            if runtime_args.get(key):
                runtime_args[key] = resolve_project_path(runtime_args[key], root)
        digest = verify_frozen_run_v2(manifest, SimpleNamespace(**runtime_args), root)
        verify_frozen_runtime_v2(manifest, config["base"], root)
        if config.get("freeze_sha256") != digest:
            raise ValueError("run freeze digest differs from bound experiment")
        frozen = json.loads(resolve_freeze_path(manifest["freeze_manifest"], root).read_text())
        expected_sources = {name: value for name, value in frozen["source_hashes"].items()
                            if name.endswith(".py") and Path(name).parts[0] in {"scripts", "wm_recovery", "integrations"}}
        if config.get("source_hashes") != expected_sources:
            raise ValueError("recorded run source hashes differ from freeze")
        variant = frozen["variants"][args["experiment_variant"]]
        if (config.get("adapter_sha256") != variant["adapter_sha256"]
                or config.get("adaptation") != variant["adaptation"]
                or config.get("threshold") is not None or config.get("calibration_sha256") is not None):
            raise ValueError("recorded adapter/calibration identity differs from frozen variant")
        if variant["adaptation"]:
            validate_adapter_inference(variant["adaptation"], config.get("adapter_merged_for_inference"), config.get("merged_lora_layers"))
    return config, {(row["condition"], row["seed"]): row for row in rows}


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)) / (1+z*z/n)
    return [float(center-radius), float(center+radius)]


def paired_difference(current, reference):
    if len(current) != len(reference) or not len(current):
        raise ValueError("paired outcomes require equal nonempty panels")
    difference = np.asarray(current, dtype=float)-np.asarray(reference, dtype=float)
    if not np.isin(current, [0, 1]).all() or not np.isin(reference, [0, 1]).all():
        raise ValueError("paired outcomes must be binary")
    wins, losses = int((difference > 0).sum()), int((difference < 0).sum())
    discordant = wins + losses
    exact_p = (min(1., 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses)+1)) / 2**discordant)
               if discordant else 1.)
    rng = np.random.default_rng(20261202)
    samples = difference[rng.integers(len(difference), size=(20000, len(difference)))].mean(1)
    return {"difference": float(difference.mean()),
            "nominal_95ci": np.quantile(samples, [.025, .975]).tolist(),
            "exact_paired_p": exact_p, "wins": wins, "losses": losses,
            "ties": int((difference == 0).sum())}


def summarize(runs, reference):
    if reference not in runs:
        raise ValueError("reference not present")
    keys = set(runs[reference][1])
    if any(set(rows) != keys for _, rows in runs.values()):
        raise ValueError("run panels differ; no unmatched-task comparisons")
    identities = [{**checked_model_identity(config["base"]),
                   **{key: config["base"].get(key) for key in ("attention_backend", "attention_implementation_sha256", "source_files_sha256")}}
                  for config, _ in runs.values()]
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("base model/encoder/attention identity mismatch")
    horizons = {config["args"]["horizon"] for config, _ in runs.values()}
    if len(horizons) != 1:
        raise ValueError("episode horizons differ")
    task_hashes = {config["task_manifest_sha256"] for config, _ in runs.values()}
    if len(task_hashes) != 1:
        raise ValueError("task manifest mismatch")
    splits = {row["split"] for _, rows in runs.values() for row in rows.values()}
    if len(splits) != 1:
        raise ValueError("mixed task splits")
    output = {"schema": "world_model_control_v2_paired_summary", "complete": True,
              "split": next(iter(splits)), "reference": reference,
              "task_manifest_sha256": next(iter(task_hashes)), "variants": {},
              "episode_horizon": next(iter(horizons)),
              "development_source_hashes_differ": len({json.dumps(config.get("source_hashes", {}), sort_keys=True) for config, _ in runs.values()}) > 1,
              "uncertainty": "Wilson intervals for rates; paired task percentile bootstrap (20000 draws) for differences; two-sided exact McNemar/binomial test on discordant pairs. Intervals and p-values are nominal with no multiplicity correction. Discrete small-sample bootstrap intervals may under-cover and must not alone establish improvement. Conditions share seeds; do not pool as independent trials."}
    for label, (config, rows) in runs.items():
        entry = {"config": config["args"], "adapter_sha256": config.get("adapter_sha256"),
                 "freeze_sha256": config.get("freeze_sha256"), "source_hashes": config.get("source_hashes", {}), "conditions": {}}
        for condition in CONDITIONS:
            selected = sorted(key for key in keys if key[0] == condition)
            if not selected:
                continue
            outcomes = [rows[key]["success"] for key in selected]
            baseline = [runs[reference][1][key]["success"] for key in selected]
            count, n = sum(outcomes), len(outcomes)
            entry["conditions"][condition] = {"successes": count, "n": n, "success_rate": count/n,
                "wilson_95ci": wilson(count, n), "vs_reference": paired_difference(outcomes, baseline),
                "mean_final_position_error": float(np.mean([rows[key]["final_position_error"] for key in selected])),
                "mean_planning_seconds": float(np.mean([rows[key]["planning_time_s"] for key in selected])),
                "total_model_rollouts": sum(rows[key]["model_rollouts"] for key in selected)}
        output["variants"][label] = entry
    return output


def render_report(summary, root):
    esc = html.escape
    cards = []
    for condition in CONDITIONS:
        bars = []
        for label, entry in summary["variants"].items():
            if condition not in entry["conditions"]:
                continue
            result = entry["conditions"][condition]
            delta = result["vs_reference"]
            bars.append(f'<div class="bar-row"><div><b>{esc(label)}</b><span>{result["successes"]}/{result["n"]} · {result["success_rate"]:.1%}</span></div><div class="track"><div class="bar" style="width:{100*result["success_rate"]:.2f}%"></div></div><small>相对基线 {100*delta["difference"]:+.1f} pp；配对 bootstrap nominal 95% CI [{100*delta["nominal_95ci"][0]:+.1f}, {100*delta["nominal_95ci"][1]:+.1f}]<br>胜/负/平 {delta["wins"]}/{delta["losses"]}/{delta["ties"]}；精确配对 p={delta["exact_paired_p"]:.3g}</small></div>')
        cards.append(f'<section><h2>{LABELS[condition]}</h2>{"".join(bars)}</section>')
    development_note = ("开发集用于方法选择，不能作为未见任务上的最终检验。" if summary["split"] == "development" else "")
    if summary["split"] == "development" and summary["development_source_hashes_differ"]:
        development_note += "开发运行的源码哈希存在差异，逐次记录见完整指标；这些运行不声称使用了完全相同的源码。"
    settings = "".join(f'<tr><td>{esc(label)}</td><td>{esc(str(entry["config"].get("proprio_objective", "embedding")))}</td><td>{entry["config"]["planning_horizon"]}</td><td>{entry["config"]["candidates"]} × {entry["config"]["iterations"]}</td><td>{esc(entry["adapter_sha256"][:12] if entry["adapter_sha256"] else "官方预训练")}</td></tr>' for label, entry in summary["variants"].items())
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>World Model Control v2</title><style>
body{{margin:0;background:#f3f5f7;color:#152133;font:16px/1.6 system-ui,sans-serif}}main{{max-width:1080px;margin:auto;padding:48px 24px}}h1{{font-size:36px;line-height:1.2;margin:12px 0}}h2{{font-size:20px}}.eyebrow{{font-size:13px;letter-spacing:.12em;color:#416a80}}.subtitle{{color:#586579}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:32px 0}}section,.note{{background:white;border:1px solid #dce3e9;border-radius:14px;padding:22px}}.bar-row{{margin:22px 0}}.bar-row>div:first-child{{display:flex;justify-content:space-between;gap:12px;font-size:13px}}.bar-row b{{overflow-wrap:anywhere}}.bar-row span{{white-space:nowrap}}.track{{background:#e9eff3;height:10px;border-radius:5px;margin:8px 0}}.bar{{background:#146c86;height:10px;border-radius:5px}}small{{font-size:11px;color:#626f80}}table{{width:100%;border-collapse:collapse;font-size:13px}}td,th{{padding:10px 8px;border-bottom:1px solid #e4e9ed;text-align:left;overflow-wrap:anywhere}}a{{color:#146c86}}.table-wrap{{overflow:auto}}@media(max-width:800px){{.grid{{grid-template-columns:1fr}}main{{padding:24px 16px}}h1{{font-size:28px}}}}</style><main>
<div class="eyebrow">LOCAL EXPERIMENT / WORLD MODEL CONTROL</div><h1>模型预测更准，控制是否真的更好？</h1><p class="subtitle">数据分区：{esc(summary["split"])} · 基线：{esc(summary["reference"])} · 所有对照使用同一组任务</p>
<div class="grid">{"".join(cards)}</div><section><h2>对照与计算预算</h2><div class="table-wrap"><table><thead><tr><th>方法</th><th>本体目标</th><th>规划步数</th><th>候选 × 迭代</th><th>适配器 SHA256</th></tr></thead><tbody>{settings}</tbody></table></div><p><a href="summary.json">完整指标 JSON</a> · <a href="episodes.csv">逐任务结果 CSV</a> · <a href="run-receipts.json">运行与文件校验</a></p></section>
<div class="note" style="margin-top:20px"><h2>如何理解这些结果</h2><p>成功要求 {summary["episode_horizon"]} 个微步以内，推杆与物体的联合位置误差小于 20 像素、角度误差小于 π/9。模型只接收画面、本体感知与动作历史。首次成功由评估器的真实状态判定，不代表模型已学会视觉成功检测。</p><p>这是本地生成、经过接触筛选的二维 PushT 图像目标实验；未使用真实机器人，也不能代表官方 benchmark 排名。每个条件共享任务种子，不能把三个条件当作独立样本。bootstrap 区间与精确配对检验均未做多重比较校正。离散小样本的 bootstrap 区间可能过于乐观，不能仅凭区间排除零就判断提升可靠。精确检验只计算结果不同的任务对；少量样本的正向差值不等于可靠提升。训练种子的稳定性需单独验证。</p><p>{esc(development_note)}</p></div></main></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="label=run-directory")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {}
    for value in args.run:
        name, path = value.split("=", 1)
        if not name or name in paths:
            parser.error("variant labels must be nonempty and unique")
        paths[name] = Path(path)
    runs = {name: load_run(path) for name, path in paths.items()}
    summary = summarize(runs, args.reference)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    with (args.out / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["variant", "condition", "seed", "success", "steps", "final_position_error", "final_angle_error", "planning_time_s"])
        writer.writeheader()
        for name, (_, rows) in runs.items():
            for key in sorted(rows):
                writer.writerow({field: name if field == "variant" else rows[key][field] for field in writer.fieldnames})
    receipts = {name: {"path": str(path), "config_sha256": sha256(path / "config.json"), "episodes_sha256": sha256(path / "episodes.jsonl")} for name, path in paths.items()}
    (args.out / "run-receipts.json").write_text(json.dumps(receipts, indent=2)+"\n")
    (args.out / "report.html").write_text(render_report(summary, args.out))
    print(json.dumps({name: {condition: f'{value["successes"]}/{value["n"]}' for condition, value in entry["conditions"].items()} for name, entry in summary["variants"].items()}))


if __name__ == "__main__":
    main()
