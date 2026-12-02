"""Build a self-contained Chinese HTML report from audited results and training JSON.

No policy is executed and no measurements are invented. Incomplete evidence is
rendered with a prominent warning and exit status 2. Demo directories are copied
as sidecar files; charts and all report styling are embedded in report.html.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import html
from io import StringIO
import json
import math
from pathlib import Path
import re
import shutil


CONDITIONS = {"clean": "无扰动", "block_shift": "物体位移扰动", "camera_shift": "相机偏移"}
POLICIES = {"frozen_mpc": "冻结预训练模型", "adapted_mpc": "LoRA 适配",
            "adapted_alarm": "LoRA + 残差告警", "residual_mpc": "LoRA + 残差告警",
            "pusher_servo": "无模型推杆参考"}
CRITERIA = {"position_tolerance_missed": "位置未达标",
            "rotation_tolerance_missed": "角度未达标",
            "position_and_rotation_tolerance_missed": "位置与角度均未达标",
            "unrecorded_goal_errors": "缺少目标误差",
            "failure_within_recorded_goal_tolerances": "成功标签与目标容差不一致"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON contains a nonfinite number")
    if isinstance(value, dict):
        for item in value.values():
            require_finite(item)
    elif isinstance(value, list):
        for item in value:
            require_finite(item)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    require_finite(value)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path.name}")
    return value


def public_value(value):
    """Keep metrics intact while shortening local paths in public report text."""
    if isinstance(value, dict):
        return {str(k): public_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [public_value(v) for v in value]
    if isinstance(value, str):
        if value.startswith("/") and "\n" not in value:
            return Path(value).name
        return re.sub(r"/(?:Users|home|private/var|tmp)/[^\s\"']+", "[本机路径]", value)
    return value


def h(value) -> str:
    return html.escape(str(value), quote=True)


def number(value, digits=3) -> str:
    return "未提供" if value is None else f"{float(value):,.{digits}f}"


def percent(value, signed=False) -> str:
    if value is None:
        return "未提供"
    return f"{100 * value:+.1f}" if signed else f"{100 * value:.1f}"


def interval(value, percentage=True) -> str:
    if not isinstance(value, list) or len(value) != 2:
        return "未提供"
    formatter = percent if percentage else number
    return f"[{formatter(value[0])}, {formatter(value[1])}]"


def rate(value) -> str:
    value = value or {}
    if value.get("rate") is None:
        return "未提供"
    return f'{value.get("count", "?")}/{value.get("total", "?")} · {percent(value["rate"])}%'


def policy_label(value) -> str:
    label = POLICIES.get(value)
    return h(value) if label is None else f'{h(label)}<span class="sub">{h(value)}</span>'


def load_training(directory: Path) -> dict:
    issues, sources = [], {}
    payloads = {}
    for name in ("training.json", "validation_controls.json", "validation_control_metadata.json"):
        path = directory / name
        if not path.is_file():
            issues.append(f"缺少 {name}")
            payloads[name] = {}
        else:
            payloads[name] = read_json(path)
            sources[name] = digest(path)
    log = payloads["training.json"]
    metadata = log.get("metadata", {})
    epochs = log.get("epochs", [])
    if not isinstance(metadata, dict) or not isinstance(epochs, list):
        raise ValueError(f"invalid training log structure: {directory.name}")
    seed = metadata.get("model_seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        issues.append("训练 RNG seed 缺失或无效")
    epoch_numbers = [entry.get("epoch") for entry in epochs]
    if not epochs or any(not isinstance(e, int) or isinstance(e, bool) for e in epoch_numbers):
        issues.append("epoch 日志为空或无效")
    elif epoch_numbers != list(range(epoch_numbers[-1] + 1)):
        issues.append("epoch 日志不连续或重复")
    configured_epochs = metadata.get("config", {}).get("epochs")
    if not epochs or epoch_numbers[-1] != configured_epochs:
        issues.append("日志尚未达到配置的最后 epoch")
    selected_epoch = metadata.get("selected_epoch")
    selected = next((entry for entry in epochs if entry.get("epoch") == selected_epoch), None)
    if selected is None:
        issues.append("找不到 selected epoch 对应的日志")
    for key in ("base_identity", "base_encoder_sha256", "base_checkpoint_sha256",
                "train_cache_manifest_sha256", "validation_cache_manifest_sha256"):
        if not metadata.get(key):
            issues.append(f"缺少模型/数据身份字段 {key}")
    if not metadata.get("train_seeds") or not metadata.get("validation_seeds"):
        issues.append("缺少训练或验证环境 seeds")
    elif set(metadata["train_seeds"]) & set(metadata["validation_seeds"]):
        issues.append("训练和验证环境 seeds 重叠")
    controls = payloads["validation_controls.json"]
    definitions = payloads["validation_control_metadata.json"]
    if definitions.get("version") != "raw_zero_current_action_v2":
        issues.append("动作控制组不是已声明的物理零动作 v2 定义")
    for mode in ("true", "shuffled", "no_action"):
        if not isinstance(controls.get(mode, {}).get("visual_mse"), (int, float)):
            issues.append(f"缺少 {mode} 动作控制组 visual MSE")
    weight = directory / "adapter.pt"
    if weight.is_file():
        sources["adapter.pt"] = digest(weight)
    else:
        issues.append("缺少 adapter.pt")
    initial_metrics = epochs[0].get("validation", {}) if epochs else {}
    selected_metrics = selected.get("validation", {}) if selected else {}
    first, best = initial_metrics.get("visual_mse"), selected_metrics.get("visual_mse")
    if first is None or best is None:
        issues.append("缺少初始或选中 epoch 的验证 visual MSE")
    true_mse = controls.get("true", {}).get("visual_mse")
    if best is not None and true_mse is not None and not math.isclose(best, true_mse, rel_tol=1e-4, abs_tol=1e-6):
        issues.append("选中 epoch 的验证 MSE 与已加载权重 controls 不一致")
    return {"label": directory.name, "model_seed": seed, "complete": not issues,
            "issues": issues, "sources": sources, "metadata": public_value(metadata),
            "epochs": epochs, "selected_epoch": selected_epoch,
            "initial_metrics": initial_metrics, "selected_metrics": selected_metrics,
            "visual_relative_reduction": None if not first or best is None else (first - best) / first,
            "controls": controls, "control_definitions": definitions,
            "adapter_sha256": sources.get("adapter.pt"),
            "adapter_bytes": weight.stat().st_size if weight.is_file() else None}


def build_payload(summary: dict, trainings: list[dict], summary_hash: str) -> dict:
    if not isinstance(summary.get("complete"), bool) or not isinstance(summary.get("comparisons"), dict):
        raise ValueError("summary lacks the audited completion/comparisons contract")
    issues = []
    if summary["complete"] is not True:
        issues.append("控制汇总未通过完整性检查")
    if summary.get("diagnostics"):
        issues.append("控制汇总包含完整性诊断")
    if summary.get("fixture_only"):
        issues.append("这是渲染测试 fixture，不是实验结果")
    if not summary.get("comparisons") or not summary.get("expected_seeds") or not summary.get("conditions"):
        issues.append("控制汇总缺少候选对比、指定 seeds 或条件")
    for policy, comparison in summary.get("comparisons", {}).items():
        if set(comparison.get("replicates", {})) != {"0", "1", "2"}:
            issues.append(f"{policy}: 未包含训练 seeds 0、1、2 的完整对比")
    seeds = [training["model_seed"] for training in trainings]
    if len(trainings) != 3 or set(seeds) != {0, 1, 2}:
        issues.append("必须提供且仅提供 RNG seeds 0、1、2 的三份独立训练")
    for training in trainings:
        issues.extend(f'{training["label"]}: {issue}' for issue in training["issues"])
    identities = [training["metadata"].get("base_identity") for training in trainings]
    if identities and any(value != identities[0] for value in identities):
        issues.append("三份训练的基础模型/encoder 身份不一致")
    weights = {training["model_seed"]: training["adapter_sha256"] for training in trainings}
    seen = set()
    for run in summary.get("runs", []):
        seed = run.get("model_seed")
        if run.get("reference_only") or seed is None:
            continue
        seen.add(seed)
        if not run.get("adapter_sha256"):
            issues.append(f'{run.get("policy")}/seed {seed}: 汇总缺少实际评测 adapter SHA256，不能确认训练权重匹配')
        elif run["adapter_sha256"] != weights.get(seed):
            issues.append(f'{run.get("policy")}/seed {seed}: 评测权重与训练目录不一致')
    if set(seeds) - seen:
        issues.append("至少一份训练权重没有对应的已记录控制运行")
    return {"schema": "simulation_world_model_report_v1", "complete": not issues,
            "fixture_only": bool(summary.get("fixture_only")), "issues": issues,
            "summary_sha256": summary_hash, "summary": public_value(deepcopy(summary)),
            "trainings": trainings, "demos": [],
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def table(headers: list[str], rows: list[list[str]], *, row_conditions=None) -> str:
    if not rows:
        return '<p class="muted">当前输入未提供这一项数据。</p>'
    body = []
    for index, cells in enumerate(rows):
        attribute = '' if row_conditions is None else f' data-filter-row="{h(row_conditions[index])}"'
        body.append(f'<tr{attribute}>' + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>')
    return '<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th>{h(head)}</th>' for head in headers) + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table></div>'


def training_svg(trainings: list[dict]) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
    colors = ("#2463bd", "#187d69", "#c97b21")
    for training, color in zip(trainings, colors):
        label = f'Seed {training["model_seed"]}'
        validation = [(row["epoch"], row.get("validation", {}).get("visual_mse")) for row in training["epochs"]]
        validation = [(epoch, value) for epoch, value in validation if value is not None]
        loss = [(row["epoch"], row.get("train_loss")) for row in training["epochs"] if row.get("train_loss") is not None]
        for axis, points in zip(axes, (validation, loss)):
            if points:
                axis.plot(*zip(*points), color=color, label=label, linewidth=1.8)
        selected = next(((epoch, value) for epoch, value in validation if epoch == training["selected_epoch"]), None)
        if selected:
            axes[0].scatter(*selected, color=color, marker="D", s=36, zorder=4)
    for axis, title, ylabel in zip(axes, ("Validation visual MSE", "Training weighted loss"), ("Visual latent MSE", "Weighted loss")):
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        if axis.lines:
            axis.legend(frameon=False)
    output = StringIO()
    fig.savefig(output, format="svg", metadata={"Date": None, "Creator": "World Model Recovery"})
    plt.close(fig)
    return output.getvalue()[output.getvalue().index("<svg"):]


def comparison_groups(summary):
    for policy, comparison in summary.get("comparisons", {}).items():
        for label, replicate in comparison.get("replicates", {}).items():
            for condition, group in replicate.get("conditions", {}).items():
                yield policy, label, condition, group


def render_report(payload: dict) -> str:
    summary, trainings = payload["summary"], payload["trainings"]
    complete, fixture = payload["complete"], payload["fixture_only"]
    status = "渲染测试样例 · 非实验结果" if fixture else ("汇总与训练身份检查通过" if complete else "证据不完整 · 仅供诊断")
    paired_rows, conditions, resource_rows, failure_rows, intensity_rows = [], [], [], [], []
    for policy, label, condition, group in comparison_groups(summary):
        paired = group.get("paired_bootstrap", {})
        difference = paired.get("difference", {})
        rates = [rate(paired.get(name)) + f'<span class="sub">Wilson 95% {interval(paired.get(name, {}).get("ci95"))}</span>'
                 for name in ("baseline", "candidate")]
        paired_rows.append([policy_label(policy), h(label), h(CONDITIONS.get(condition, condition)),
                            str(paired.get("n_pairs", 0)), *rates,
                            percent(difference.get("delta"), signed=True), interval(difference.get("bootstrap_ci95")),
                            interval(difference.get("delta_ci95")), f'{len(group.get("wins", []))} / {len(group.get("losses", []))}'])
        conditions.append(condition)
        for name, metrics in group.get("policies", {}).items():
            resource_rows.append([policy_label(name), h(label), h(CONDITIONS.get(condition, condition)),
                                  number(metrics.get("elapsed_s", {}).get("median")),
                                  number(metrics.get("planning_time_s", {}).get("median")),
                                  number(metrics.get("model_rollouts", {}).get("mean"), 1),
                                  number(metrics.get("model_calls", {}).get("mean"), 1),
                                  number(metrics.get("rejections", {}).get("mean"), 2)])
        for name, failures in group.get("failure_analysis", {}).items():
            reasons = '；'.join(f'{h(CRITERIA.get(key, key))}: {value}' for key, value in failures.get("failure_criteria", {}).items()) or "无已记录失败"
            ids = ", ".join(map(str, failures.get("failed_seeds", []))) or "无"
            failure_rows.append([policy_label(name), h(label), h(CONDITIONS.get(condition, condition)), h(ids), reasons])
        for name, intensity in group.get("disturbance_intensity", {}).items():
            if condition != "block_shift":
                continue
            values = intensity.get("actual_shift_pixels", {})
            intensity_rows.append([policy_label(name), h(label), str(intensity.get("assigned_episodes", "未提供")),
                                   f'{number(values.get("min"))} / {number(values.get("median"))} / {number(values.get("max"))}',
                                   f'{intensity.get("effective_count", "未提供")} / {intensity.get("assigned_episodes", "未提供")}',
                                   str(intensity.get("actual_shift_unknown", "未提供"))])
    training_rows = []
    for item in trainings:
        controls = item["controls"]
        training_rows.append([h(item["model_seed"]), "完整" if item["complete"] else "未完整",
                              h(item["selected_epoch"]), number(item["initial_metrics"].get("visual_mse"), 6),
                              number(item["selected_metrics"].get("visual_mse"), 6),
                              "未提供" if item["visual_relative_reduction"] is None else percent(item["visual_relative_reduction"], signed=True) + "%",
                              number(controls.get("shuffled", {}).get("visual_mse"), 6),
                              number(controls.get("no_action", {}).get("visual_mse"), 6)])
    reference_rows = []
    for name, reference in summary.get("reference_baselines", {}).items():
        for condition, group in reference.get("conditions", {}).items():
            metrics = group.get("summary", {})
            reference_rows.append([policy_label(name), h(CONDITIONS.get(condition, condition)), rate(metrics.get("success")),
                                   interval(metrics.get("success", {}).get("ci95")), number(metrics.get("elapsed_s", {}).get("median"))])
    source_rows = [["summary.json", f'<code>{h(payload["summary_sha256"])}</code>']]
    for training in trainings:
        for name, value in training["sources"].items():
            source_rows.append([h(training["label"] + "/" + name), f'<code>{h(value)}</code>'])
    budget_rows = [[h(key), h(value)] for key, value in summary.get("budget", {}).items()]
    diagnostic_rows = [[h(issue)] for issue in payload["issues"]]
    diagnostic_rows.extend([[h(json.dumps(item, ensure_ascii=False))] for item in summary.get("diagnostics", [])])
    demo_html = ''.join(f'<a class="demo" href="{h(item["href"])}"><strong>{h(item["label"])}</strong><span>{h(item["split"])} · {h(item["policy"])} · 打开真实记录</span></a>' for item in payload["demos"])
    if not demo_html:
        demo_html = '<p class="muted">这份输入尚未关联演示文件。</p>'
    options = '<option value="all">全部条件</option>' + ''.join(f'<option value="{h(c)}">{h(CONDITIONS.get(c, c))}</option>' for c in summary.get("conditions", []))
    limitations = [
        "这是二维仿真中的图像目标推动实验；未验证真机迁移、三维操作或语言理解能力。",
        "验证集预测损失下降不等于闭环控制收益；动作控制组与实际任务结果分别报告。",
        "每个训练 seed、每个扰动条件分别配对。共享的预训练 baseline 被重复引用，不构成额外独立样本；这里不汇总成虚增样本量的总成功率。",
        "Bootstrap 区间是探索性、未经多重比较校正的区间。小样本全成或全败可能产生零宽区间，不能解释为确定性；同时保留 Wilson 成功率区间与保守配对差值区间。",
        "总耗时包含运行和捕获开销；设备、实现与预算变化不能直接解释为算法加速。成功提前停止的实际调用总数可以更低。",
        "物体位移扰动以实际记录的位移强度描述；弱扰动与强度未知任务仍保留在指定 seeds 的成功率分母中。",
        "绿色固定参考的 coverage 是诊断值。任务是否成功依照目标图像的 pose criterion，不能替换为绿色目标重叠率。",
        "本地分区互斥不证明与官方基础模型的未知预训练数据完全无重叠。告警残差也不是任务成功概率。",
    ]
    css = '''body{margin:0;background:#edf2f7;color:#16243a;font-family:ui-sans-serif,system-ui,-apple-system,"PingFang SC",sans-serif}*{box-sizing:border-box}[hidden]{display:none!important}main{max-width:1440px;padding:36px 24px 70px;margin:auto}h1{font-size:clamp(28px,3.6vw,44px);letter-spacing:-.04em;line-height:1.15;margin:14px 0}h2{font-size:22px;margin:0 0 14px}p,li{line-height:1.75}.eyebrow{font-size:12px;letter-spacing:.12em;color:#3262a8;font-weight:700}.status{display:inline-block;background:#e0eee7;color:#22634b;padding:7px 12px;border-radius:6px;font-weight:650;font-size:13px}.status.incomplete{background:#ffe3e7;color:#9d2941}.lede{max-width:1000px;color:#526178}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin:24px 0}.card,section{background:#fff;border:1px solid #dce3ee;border-radius:13px}.card{padding:18px}.card span{font-size:12px;color:#5d6b80}.card strong{display:block;font-size:24px;margin-top:7px}section{padding:24px;margin-top:22px}.table-wrap{max-width:100%;overflow:auto;border:1px solid #e1e7ef;border-radius:8px}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;vertical-align:top;padding:12px 11px;border-bottom:1px solid #e5eaf1;line-height:1.5}th{background:#f1f5fa;color:#4a5b75;white-space:nowrap}tr:last-child td{border:0}td{font-variant-numeric:tabular-nums;min-width:70px}.sub{display:block;font-size:10px;color:#6b778b;margin-top:3px}.muted,.note{font-size:13px;color:#5d6b80}.note{margin:12px 0 18px}.chart svg{max-width:100%;height:auto;display:block}code{font-size:11px;overflow-wrap:anywhere}details{margin-top:18px}summary{cursor:pointer;font-weight:650;margin-bottom:14px}.demo{display:inline-flex;flex-direction:column;gap:6px;text-decoration:none;color:#255fb4;padding:15px;border:1px solid #cbd9ec;border-radius:8px;margin:0 12px 12px 0}.demo span{color:#5d6b80;font-size:12px}.filter{display:flex;align-items:center;gap:12px;margin:14px 0;font-size:13px}select{font:inherit;padding:7px 10px;border-radius:6px;border:1px solid #cbd6e5;background:white}a{color:#255fb4}.fixture{border:3px solid #b0354a;padding:15px;border-radius:8px;background:#fff0f2;font-weight:700;margin:16px 0}footer{font-size:12px;color:#617086;margin-top:22px}@media(max-width:760px){main{padding:25px 12px}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}section{padding:17px}.chart{overflow:auto}.chart svg{min-width:650px}h2{font-size:20px}}'''
    fixture_warning = '<div class="fixture">仅用于报告渲染测试。这里的 fixture 数值不是实际实验结果，不得发布为模型表现。</div>' if fixture else ''
    parts = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>模拟世界模型闭环实验</title><style>', css, '</style></head><body><main>',
             '<div class="eyebrow">SIMULATION WORLD-MODEL EXPERIMENT</div><h1>模拟世界模型闭环实验</h1>',
             f'<span class="status {"" if complete else "incomplete"}">{h(status)}</span>', fixture_warning,
             '<p class="lede">从官方 DINO-WM 基础模型出发，分别检查 LoRA 的预测变化、固定预算下的真实闭环结果，以及残差告警是否改变结果。以下表格和曲线直接读取训练与评估 JSON，不手填成功率。</p>',
             '<div class="cards">',
             f'<div class="card"><span>评估分区</span><strong>{h(summary.get("split", "未声明"))}</strong></div>',
             f'<div class="card"><span>指定环境 seeds</span><strong>{len(summary.get("expected_seeds", []))}</strong></div>',
             f'<div class="card"><span>完整训练记录</span><strong>{sum(item["complete"] for item in trainings)} / 3</strong></div>',
             f'<div class="card"><span>评估条件</span><strong>{len(summary.get("conditions", []))}</strong></div></div>',
             '<section><h2>真实闭环结果</h2>',
             f'<p class="note">主基线：{h(summary.get("baseline", "未提供"))}。成功定义：{h(summary.get("success_metric", "未提供"))}。差值单位为百分点；每行保留独立的训练 seed 和条件。</p>',
             f'<label class="filter">查看条件 <select id="condition-filter">{options}</select></label>',
             table(["候选策略", "训练 seed", "条件", "配对 N", "基线成功", "候选成功", "差值 pp", "配对 bootstrap 95%", "保守差值 95%", "赢 / 输"], paired_rows, row_conditions=conditions),
             '<p class="note">零宽 bootstrap 区间不是确定性保证。完整 Wilson 区间、配对种子与原始诊断保留在随附 report-data.json。</p></section>',
             '<section><h2>训练与一步预测</h2><div class="chart">', training_svg(trainings), '</div>',
             '<p class="note">菱形表示按验证目标选中的 epoch。左图是 visual latent MSE，右图是 visual + (10/384) × proprio 的训练损失，二者不是同一量。三个训练 seed 共享同一官方基础 checkpoint。</p>',
             table(["训练 seed", "记录状态", "选中 epoch", "初始 visual MSE", "选中 visual MSE", "相对下降", "打乱动作 MSE", "物理零动作 MSE"], training_rows), '</section>',
             '<section><h2>真实轨迹</h2><p class="note">三栏分别显示 RGB 目标、潜在世界模型预测的解码图像与实际观测。模型在物理仿真中执行闭环控制，网页是该记录的回放；播放速度只便于查看，不代表模型规划延迟或机器人实时速度。演示案例不替代全量统计，开发轨迹不作为最终评测或适配收益。</p>', demo_html, '</section>',
             '<section><h2>计算成本与失败</h2><details><summary>规划资源与测量延时</summary>',
             table(["策略", "对应训练 seed", "条件", "总耗时中位数 s", "规划耗时中位数 s", "平均 imagined rollouts", "平均模型调用", "平均历史重置"], resource_rows),
             '<p class="note">同一 pretrained baseline 的资源记录可能在多个配对表中重复展示；不能相加当作独立运行。</p></details>',
             '<details><summary>失败任务与容差</summary>', table(["策略", "对应训练 seed", "条件", "失败 seeds", "已记录失败标准"], failure_rows), '</details>',
             '<details><summary>物理扰动实际强度</summary>', table(["策略", "对应训练 seed", "指定任务数", "位移 min / median / max px", "至少 30px / 指定数", "强度未知"], intensity_rows),
             '<p class="note">30px 阈值只用于强度描述。弱扰动与未知强度样本没有从主结果分母删除；相机像素偏移不混入物理位移。</p></details></section>',
             '<section><h2>无模型参考</h2><p class="note">推杆参考只描述同任务下的低成本表现；其输入和计算量与 CEM 不匹配，不能作为等算力的因果对照。</p>',
             table(["参考策略", "条件", "成功", "Wilson 95%", "总耗时中位数 s"], reference_rows), '</section>',
             '<section><h2>结论的适用范围</h2><ul>', ''.join(f'<li>{h(item)}</li>' for item in limitations), '</ul>',
             '<details><summary>汇总器原始限制说明</summary><ul>', ''.join(f'<li>{h(item)}</li>' for item in summary.get("limitations", [])), '</ul></details></section>',
             '<section><h2>可核验来源</h2>', '<p class="note">报告已缩短本机绝对路径。数值未更改，原始输入 hash 保留；下方来源 hash 不是公开下载地址。</p>',
             '<details><summary>完整性诊断</summary>', table(["待处理项"], diagnostic_rows), '</details>',
             '<details><summary>固定预算</summary>', table(["参数", "实际值"], budget_rows), '</details>',
             '<details><summary>输入文件 SHA256</summary>', table(["文件", "SHA256"], source_rows), '</details>',
             '<p><a href="report-data.json">查看报告数据 JSON</a> · <a href="report-manifest.json">查看生成来源清单</a></p></section>',
             f'<footer>生成于 {h(payload["created_utc"])}。无外部字体、图片或脚本依赖；图表以内嵌 SVG 提供。研究证据不等同于外部采用、合作或录用结果。</footer>',
             '</main><script>document.getElementById("condition-filter").addEventListener("change",event=>{document.querySelectorAll("[data-filter-row]").forEach(row=>{row.hidden=event.target.value!=="all"&&row.dataset.filterRow!==event.target.value;});});</script></body></html>']
    return ''.join(parts)


def copy_demos(paths: list[Path], output: Path) -> list[dict]:
    demos = []
    for index, path in enumerate(paths, start=1):
        if not path.is_dir() or not (path / "index.html").is_file():
            raise ValueError("each --demo must be a directory containing index.html")
        if any(item.is_symlink() for item in path.rglob("*")):
            raise ValueError("demo bundle must not contain symlinks")
        manifest = next((path / name for name in ("gallery-manifest.json", "render-manifest.json") if (path / name).is_file()), None)
        if manifest is None:
            raise ValueError("demo needs a recorded trace/gallery provenance manifest")
        metadata = read_json(manifest)
        hashes = metadata.get("files_sha256", metadata.get("output_sha256", {}))
        if not hashes:
            raise ValueError("demo manifest lacks file hashes")
        for name, expected in hashes.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or not (path / relative).is_file() or digest(path / relative) != expected:
                raise ValueError(f"demo integrity check failed: {path.name}/{name}")
        destination = output / "demos" / f"demo-{index}"
        shutil.copytree(path, destination)
        demos.append({"label": path.name, "href": f"demos/demo-{index}/index.html",
                      "split": metadata.get("split", "分区以演示原始记录为准"),
                      "policy": metadata.get("policy", "查看演示"),
                      "source_manifest_sha256": digest(manifest)})
    return demos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="summary directory or summary.json")
    parser.add_argument("--training", type=Path, nargs=3, required=True, metavar=("SEED0", "SEED1", "SEED2"))
    parser.add_argument("--demo", type=Path, nargs="*", default=[], help="recorded demo/gallery directories to copy")
    parser.add_argument("--out", type=Path, required=True, help="new directory for report.html and receipts")
    args = parser.parse_args()
    summary_path = args.summary / "summary.json" if args.summary.is_dir() else args.summary
    summary = read_json(summary_path)
    trainings = [load_training(directory) for directory in args.training]
    payload = build_payload(summary, trainings, digest(summary_path))
    args.out.mkdir(parents=True, exist_ok=False)
    payload["demos"] = copy_demos(args.demo, args.out)
    (args.out / "report-data.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (args.out / "report.html").write_text(render_report(payload))
    manifest = {"schema": "simulation_world_model_report_receipt_v1", "complete": payload["complete"],
                "fixture_only": payload["fixture_only"], "source_summary_sha256": payload["summary_sha256"],
                "renderer_source_sha256": digest(Path(__file__)), "demos": payload["demos"],
                "outputs": {name: digest(args.out / name) for name in ("report.html", "report-data.json")},
                "transformations": ["local path strings shortened for public display", "metrics preserved", "SVG plots rendered from training epoch JSON"]}
    (args.out / "report-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"report": str(args.out / "report.html"), "complete": payload["complete"],
                      "fixture_only": payload["fixture_only"], "diagnostics": len(payload["issues"])}, ensure_ascii=False))
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
