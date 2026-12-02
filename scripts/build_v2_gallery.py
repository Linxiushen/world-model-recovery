"""Build an offline, time-aligned comparison from fixed evaluate_control captures.

Example:
  python -m scripts.build_v2_gallery --run baseline=artifacts/base \
    --run position=artifacts/position --out results/v2/gallery

The defaults always request seeds 20000,20001,20002 under all three conditions.
Missing captures fail the build. No success filtering, simulation, interpolation,
model inference, or external web assets are used. All PNGs are also embedded in
index.html, which can be opened directly without a server.
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .render_demo import load_trace
except ImportError:
    from render_demo import load_trace


DEFAULT_SEEDS = (20000, 20001, 20002)
CONDITIONS = ("clean", "block_shift", "camera_shift")


def parse_run(value):
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("run must be LABEL=PATH")
    return label.strip(), Path(path).expanduser().resolve()


def read_captures(runs, seeds, conditions):
    """Validate every requested capture before creating any output files."""
    missing = []
    for label, directory in runs:
        for name in ("config.json", "episodes.jsonl"):
            if not (directory / name).is_file():
                missing.append(f"{label}: {directory / name}")
        for seed in seeds:
            for condition in conditions:
                for suffix in (".npz", ".json"):
                    path = directory / f"{condition}_{seed}{suffix}"
                    if not path.is_file():
                        missing.append(f"{label}: {path}")
    if missing:
        raise ValueError("Missing requested capture inputs; no subset was selected:\n" + "\n".join(missing))
    captures, reference = [], {}
    task_manifest_hash = None
    for label, directory in runs:
        config = json.loads((directory / "config.json").read_text())
        if config.get("complete") is not True:
            raise ValueError(f"{label}: source run is incomplete")
        current_hash = config.get("task_manifest_sha256")
        if current_hash:
            if task_manifest_hash is not None and current_hash != task_manifest_hash:
                raise ValueError(f"{label}: methods use different task manifests")
            task_manifest_hash = current_hash
        episodes = []
        for seed in seeds:
            for condition in conditions:
                path = directory / f"{condition}_{seed}.npz"
                trace = load_trace(path)
                if trace.seed != seed or trace.condition != condition:
                    raise ValueError(f"{path}: episode identity mismatch")
                if trace.predicted_steps is None:
                    raise ValueError(f"{path}: explicit predicted_steps are required")
                if np.any(np.diff(trace.predicted_steps) <= 0):
                    raise ValueError(f"{path}: prediction target steps must strictly increase")
                if trace.result is None:
                    raise ValueError(f"{path}: matching episode result is missing")
                if trace.capture_view != "policy_rgb":
                    raise ValueError(f"{path}: capture must be declared policy_rgb")
                if any(row["success"] for row in trace.rows[:-1]):
                    raise ValueError(f"{path}: expected first-hit early stop, found frames after success")
                if trace.actual.shape[1:] != trace.predicted.shape[1:] or trace.goal.shape != trace.actual.shape[1:]:
                    raise ValueError(f"{path}: actual, predicted, and goal image sizes differ")
                key = (seed, condition)
                if key in reference:
                    first = reference[key]
                    if not np.array_equal(trace.goal, first.goal) or not np.array_equal(trace.actual[0], first.actual[0]):
                        raise ValueError(f"{path}: methods do not share identical initial and goal observations")
                else:
                    reference[key] = trace
                episodes.append((trace, config.get("args", {}).get("horizon")))
        captures.append((label, directory, episodes))
    return captures, task_manifest_hash


def save_frame(array, out, relative):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG", optimize=True)
    content = stream.getvalue()
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {"png": relative.as_posix(),
            "src": "data:image/png;base64," + base64.b64encode(content).decode("ascii")}


def build_gallery(runs, out, seeds=DEFAULT_SEEDS, conditions=CONDITIONS):
    if not runs or len({label for label, _ in runs}) != len(runs):
        raise ValueError("at least one uniquely labeled run is required")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be unique nonnegative integers")
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - set(CONDITIONS):
        raise ValueError("conditions must be unique supported conditions")
    captures, task_manifest = read_captures(runs, seeds, conditions)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"output already exists: {out}; choose a new directory")
    out.mkdir(parents=True)
    data = {"schema": "world_model_v2_gallery_v1", "seeds": list(seeds),
            "conditions": list(conditions), "control_hz": 10,
            "selection": "fixed requested seed/condition cross-product; no success filtering",
            "time_alignment": "latest actual observation and latest forecast target at or before shared microstep; no interpolation",
            "task_manifest_sha256": task_manifest, "runs": []}
    for run_index, (label, directory, episodes) in enumerate(captures):
        run = {"label": label, "source_directory_name": directory.name, "episodes": {}}
        for trace, horizon in episodes:
            key = f"{trace.condition}_{trace.seed}"
            asset = Path("assets") / f"run-{run_index:02d}" / key
            actual = [save_frame(frame, out, asset / f"actual-{i:03d}.png")
                      for i, frame in enumerate(trace.actual)]
            # Frame zero in evaluate_control is an observation placeholder, not a prediction.
            predicted = [None] + [save_frame(frame, out, asset / f"predicted-{i:03d}.png")
                                  for i, frame in enumerate(trace.predicted[1:], start=1)]
            run["episodes"][key] = {
                "seed": trace.seed, "condition": trace.condition, "policy": trace.policy,
                "steps": trace.steps.tolist(), "predicted_steps": trace.predicted_steps.tolist(),
                "actual": actual, "predicted": predicted,
                "goal": save_frame(trace.goal, out, asset / "goal.png"),
                "success": trace.result["success"], "end_step": int(trace.steps[-1]),
                "episode_horizon": horizon, "first_hit_step": int(trace.steps[-1]) if trace.result["success"] else None,
                "provenance": trace.provenance,
                "rows": [{key: row.get(key) for key in (
                    "step", "prediction_step", "prediction_error", "alarm", "success",
                    "position_error", "angle_error", "predicted_visual_cost", "predicted_proprio_cost")}
                    for row in trace.rows],
            }
        data["runs"].append(run)
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (out / "gallery.json").write_text(serialized + "\n")
    # Prevent a run label containing HTML from terminating the JSON script node.
    embedded = serialized.replace("<", "\\u003c")
    (out / "index.html").write_text(HTML.replace("__GALLERY_DATA__", embedded))
    return {"html": str(out / "index.html"), "json": str(out / "gallery.json"),
            "runs": len(runs), "episodes": len(runs) * len(seeds) * len(conditions)}


HTML = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>World Model v2 · 实测闭环对照</title>
<style>
:root{color-scheme:dark;font-family:ui-sans-serif,system-ui,-apple-system,"PingFang SC",sans-serif;color:#e8edf5;background:#10141c}
*{box-sizing:border-box}body{margin:0}main{max-width:1200px;margin:auto;padding:30px 22px 70px}h1{font-size:28px;letter-spacing:-.5px;margin:0 0 10px}h2{font-size:18px;margin:0}p{line-height:1.65;color:#b8c4d5;margin:8px 0}small,.sub{font-size:12px;color:#9baac0}.controls{position:sticky;top:0;z-index:2;background:#18212ff5;border:1px solid #344157;border-radius:12px;padding:14px;margin:22px 0;backdrop-filter:blur(12px)}.toolbar,.methods,.title{display:flex;gap:14px;align-items:center;flex-wrap:wrap}.title{justify-content:space-between;margin-bottom:14px}.toolbar label{display:flex;gap:8px;align-items:center}button,select{border:1px solid #4f6077;border-radius:7px;background:#263448;color:#f3f6fb;padding:7px 12px;font:inherit}button{cursor:pointer}button:disabled{opacity:.5}.methods{margin:12px 0}.methods label{font-size:13px;cursor:pointer}.timeline{display:flex;align-items:center;gap:16px}.timeline input{flex:1;min-width:100px;accent-color:#76aef7}.clock{font-variant-numeric:tabular-nums;min-width:180px}article{background:#18202c;border:1px solid #334157;border-radius:12px;padding:18px;margin-bottom:20px}.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.tile{min-width:0}.imagebox{position:relative;aspect-ratio:1;background:#222b39;border-radius:8px;overflow:hidden;display:flex;align-items:center;justify-content:center}.imagebox img{width:100%;height:100%;object-fit:contain;display:block}.placeholder{padding:20px;text-align:center;line-height:1.7;color:#98a8bf}.caption{min-height:64px;line-height:1.55;font-size:13px;color:#cad5e5;margin-top:8px}.kicker{color:#88b6ff;font-size:12px;margin:0 0 7px}.badge{border:1px solid #4e637c;color:#c5d7f0;border-radius:6px;padding:4px 8px;font-size:12px}.warning{color:#f4c782}.facts{border-top:1px solid #334157;margin-top:12px;padding-top:10px;font-size:12px;color:#aebdd1;line-height:1.7}details{margin-top:12px;color:#97aac4;font-size:12px}pre{white-space:pre-wrap;word-break:break-all}.empty{text-align:center;padding:35px;color:#aabbce}@media(max-width:650px){main{padding:20px 10px}h1{font-size:23px}.tiles{gap:7px}article{padding:12px}.caption{font-size:11px}.clock{min-width:145px;font-size:12px}.toolbar{gap:8px}.toolbar select{max-width:150px}.kicker{font-size:10px}}
</style>
<main><h1>World Model v2 · 实测闭环对照</h1>
<p>固定任务、固定扰动，查看各方法实际看到的画面，以及 DINO decoder 生成的预测重建。全部画面来自保存的实验 capture；没有插值或补帧。</p>
<p class="sub">统一时间轴为模拟 microstep（10 Hz），不含规划计算耗时。每种方法分别显示该时刻之前最近的实测观测和预测目标时刻。预测重建不是未来真值。成功指评测器检测到首次达标并提前结束，不代表模型自主识别成功或稳定保持。</p>
<section class="controls"><div class="toolbar"><label>任务 <select id="seed"></select></label><label>条件 <select id="condition"></select></label><button id="play">播放</button><button id="reset">回到起点</button><label>播放速度 <select id="speed"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label></div><div id="methods" class="methods"></div><div class="timeline"><input id="time" type="range" min="0" max="75" value="0" step="1" aria-label="共享 microstep 时间轴"><output id="clock" class="clock"></output></div></section>
<div id="cards"></div><p class="sub">保留全部预选任务及失败轨迹。原始时间与文件 SHA-256 见每个方法的“来源与记录”。配套 PNG 和 gallery.json 可独立检查；本 HTML 自包含，离线可播放。</p></main>
<script type="application/json" id="gallery-data">__GALLERY_DATA__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById('gallery-data').textContent);
const $=id=>document.getElementById(id), visible=new Set(data.runs.map((_,i)=>i));
let timer=null, cards=[];
function latestIndex(steps,time){let index=-1;for(let i=0;i<steps.length&&steps[i]<=time;i++)index=i;return index;}
function node(tag,text,cls){const value=document.createElement(tag);if(text!==undefined)value.textContent=text;if(cls)value.className=cls;return value;}
function option(select,value,text){const item=node('option',text);item.value=String(value);select.append(item);}
function pause(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='播放';}
function imageTile(title){const tile=node('div',undefined,'tile'),heading=node('div',title,'kicker'),box=node('div',undefined,'imagebox'),img=node('img'),empty=node('div','尚无对应目标时刻的预测','placeholder'),caption=node('div',undefined,'caption');img.alt=title;box.append(img,empty);tile.append(heading,box,caption);return{tile,img,empty,caption};}
function setFrame(tile,frame,label){tile.img.hidden=!frame;tile.img.style.display=frame?'block':'none';tile.empty.hidden=Boolean(frame);if(frame&&tile.img.getAttribute('src')!==frame.src)tile.img.src=frame.src;tile.caption.textContent=label;}
function update(){const t=Number($('time').value);$('clock').textContent=`t=${t} microsteps · ${(t/data.control_hz).toFixed(1)} s`;
 for(const card of cards){const e=card.episode,ai=latestIndex(e.steps,t),pi=latestIndex(e.predicted_steps,t),actualStep=e.steps[ai],ended=t>=e.end_step;
  const held=t>actualStep?`；保持最近观测（距当前 ${t-actualStep} 步）`:'';
  setFrame(card.actual,e.actual[ai],`实测 t=${actualStep}${held}${ended?'；轨迹已结束':''}`);
  if(pi<1){setFrame(card.predicted,null,`尚无目标时刻 ≤ ${t} 的预测；首个预测目标 t=${e.predicted_steps[1]}。初始帧不是预测。`);}
  else{const target=e.predicted_steps[pi],origin=e.steps[pi-1],partial=e.steps[pi]<target;
   setFrame(card.predicted,e.predicted[pi],`预测目标 t=${target}，生成依据为实测 t=${origin}${target<t?'；保持最近预测目标帧':''}${partial?`；仅执行至 t=${e.steps[pi]}，预测区间未完整执行`:''}。`);
   card.predicted.caption.classList.toggle('warning',partial||actualStep!==target);
  }
  if(pi<1)card.predicted.caption.classList.remove('warning');
  card.status.textContent=ended?(e.success?`评测器首次达标 t=${e.first_hit_step} · 已停止`:`t=${e.end_step} 结束 · 未达标`):`进行中 · 最近实测 t=${actualStep}`;
  const row=ai>0?e.rows[ai-1]:null;
  const format=value=>typeof value==='number'?value.toFixed(4):'—';
  card.facts.textContent=row?`实测 t=${actualStep} 的评测记录：联合位置误差 ${format(row.position_error)} px · 角度误差 ${format(row.angle_error)} rad · 残差报警 ${row.alarm?'是':'否'}。${pi>0&&actualStep!==e.predicted_steps[pi]?' 当前实测与预测目标时刻不同，不能逐像素直接比较。':''}`:'初始实测观测；尚未执行在线动作。';
 }
}
function rebuild(){pause();cards=[];$('cards').replaceChildren();const key=`${$('condition').value}_${$('seed').value}`;
 const episodes=data.runs.map(run=>run.episodes[key]);$('time').max=Math.max(...episodes.map(e=>Math.max(e.end_step,e.predicted_steps.at(-1))));$('time').value=0;
 data.runs.forEach((run,index)=>{if(!visible.has(index))return;const e=run.episodes[key],article=node('article'),title=node('div',undefined,'title'),name=node('h2',run.label),status=node('span',undefined,'badge'),tiles=node('div',undefined,'tiles');
  title.append(name,status);const actual=imageTile('ACTUAL · 实测观测'),predicted=imageTile('PREDICTED · DINO 解码重建'),goal=imageTile('GOAL · 固定目标');
  tiles.append(actual.tile,predicted.tile,goal.tile);setFrame(goal,e.goal,'该任务的固定目标图像；目标不随播放时间改变。');const facts=node('div',undefined,'facts'),details=node('details'),summary=node('summary','来源与记录'),pre=node('pre',JSON.stringify({run:run.label,source_directory:run.source_directory_name,seed:e.seed,condition:e.condition,policy:e.policy,first_hit_step:e.first_hit_step,episode_end:e.end_step,episode_horizon:e.episode_horizon,actual_steps:e.steps,prediction_target_steps:e.predicted_steps,...e.provenance},null,2));details.append(summary,pre);article.append(title,tiles,facts,details);$('cards').append(article);cards.push({episode:e,actual,predicted,status,facts});
 });if(!cards.length)$('cards').append(node('div','请勾选至少一种方法。','empty'));update();
}
for(const seed of data.seeds)option($('seed'),seed,`Seed ${seed}`);
const conditionNames={clean:'Clean · 无扰动',block_shift:'Block shift · 物体位移',camera_shift:'Camera shift · 相机偏移'};
for(const condition of data.conditions)option($('condition'),condition,conditionNames[condition]||condition);
data.runs.forEach((run,index)=>{const label=node('label'),check=node('input');check.type='checkbox';check.checked=true;check.addEventListener('change',()=>{check.checked?visible.add(index):visible.delete(index);rebuild();});label.append(check,document.createTextNode(' '+run.label));$('methods').append(label);});
$('seed').addEventListener('change',rebuild);$('condition').addEventListener('change',rebuild);$('time').addEventListener('input',()=>{pause();update();});$('reset').addEventListener('click',()=>{pause();$('time').value=0;update();});$('speed').addEventListener('change',pause);
$('play').addEventListener('click',()=>{if(timer!==null){pause();return;}if(Number($('time').value)>=Number($('time').max))$('time').value=0;$('play').textContent='暂停';timer=setInterval(()=>{const next=Number($('time').value)+1;$('time').value=Math.min(next,Number($('time').max));update();if(next>=Number($('time').max))pause();},1000/data.control_hz/Number($('speed').value));});
rebuild();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=parse_run, required=True, metavar="LABEL=PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    args = parser.parse_args()
    try:
        result = build_gallery(args.run, args.out, args.seeds, args.conditions)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
