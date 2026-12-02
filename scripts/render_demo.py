"""Render recorded control traces as an offline HTML player and contact sheet.

This script reads evaluate_control artifacts. It never runs a policy, invents
frames, interpolates a trajectory, or selects a successful episode. Frame zero
is explicitly an observation, not a forecast. Incomplete action strides are
marked as temporally incomparable with the recorded five-step forecast.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import html
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Trace:
    actual: np.ndarray
    predicted: np.ndarray
    goal: np.ndarray
    steps: np.ndarray
    rows: list[dict[str, Any]]
    seed: int
    policy: str
    condition: str
    capture_view: str
    threshold: float | None
    result: dict[str, Any] | None
    provenance: dict[str, Any]
    predicted_steps: np.ndarray | None = None
    control_hz: int = 10
    frameskip: int = 5

    def validate(self) -> None:
        if self.steps.ndim != 1 or not np.issubdtype(self.steps.dtype, np.integer):
            raise ValueError("steps must be a one-dimensional integer array")
        n = len(self.steps)
        if n < 2 or self.steps[0] != 0 or np.any(np.diff(self.steps) <= 0):
            raise ValueError("trace must begin at step zero and advance monotonically")
        if np.any(np.diff(self.steps) > self.frameskip):
            raise ValueError("trace contains a gap larger than one model stride")
        for name, frames in (("actual", self.actual), ("predicted", self.predicted)):
            if frames.ndim != 4 or frames.shape[0] != n or frames.shape[-1] != 3:
                raise ValueError(f"{name} must contain one RGB image per recorded step")
            if frames.dtype != np.uint8 or min(frames.shape[1:3]) < 16:
                raise ValueError(f"{name} must contain uint8 RGB images of size at least 16")
        if self.goal.ndim != 3 or self.goal.shape[-1] != 3 or self.goal.dtype != np.uint8:
            raise ValueError("goal must be one uint8 RGB image")
        if self.predicted_steps is not None:
            if self.predicted_steps.shape != (n,) or not np.issubdtype(self.predicted_steps.dtype, np.integer):
                raise ValueError("predicted_steps must be one integer per recorded frame")
            if self.predicted_steps[0] != 0:
                raise ValueError("initial predicted_steps placeholder must be zero")
        if len(self.rows) != n - 1:
            raise ValueError("JSON rows must align exactly with noninitial frames")
        for index, row in enumerate(self.rows, start=1):
            if row.get("step") != int(self.steps[index]):
                raise ValueError(f"JSON step does not match frame {index}")
            expected_prediction_step = int(self.steps[index - 1]) + self.frameskip
            if row.get("prediction_step", expected_prediction_step) != expected_prediction_step:
                raise ValueError("JSON forecast target differs from the executed stride start plus five")
            if self.predicted_steps is not None and self.predicted_steps[index] != expected_prediction_step:
                raise ValueError("NPZ forecast target differs from its corresponding JSON action chunk")
            count = int(self.steps[index] - self.steps[index - 1])
            actions = np.asarray(row.get("applied_actions"), dtype=float)
            if actions.shape != (count, 2) or not np.isfinite(actions).all():
                raise ValueError(f"applied actions do not match frame {index} timing")
            if not isinstance(row.get("alarm"), bool) or not isinstance(row.get("success"), bool):
                raise ValueError("alarm and success must be recorded booleans")
            error = row.get("prediction_error")
            if error is not None and (not isinstance(error, (int, float)) or not math.isfinite(error) or error < 0):
                raise ValueError("prediction_error must be null or a finite nonnegative number")
            if count != self.frameskip and error is not None:
                raise ValueError("partial action strides cannot have a comparable forecast error")
        if self.result is not None:
            if self.result.get("steps") != int(self.steps[-1]) or self.result.get("success") != self.rows[-1]["success"]:
                raise ValueError("episode summary disagrees with the recorded endpoint")
        if self.threshold is not None and (not math.isfinite(self.threshold) or self.threshold < 0):
            raise ValueError("alarm threshold must be finite and nonnegative")

    def frame_metadata(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self.steps):
            raise IndexError(index)
        row = None if index == 0 else self.rows[index - 1]
        stride = 0 if row is None else int(self.steps[index] - self.steps[index - 1])
        full = stride == self.frameskip
        forecast_step = None if row is None else int(row.get("prediction_step", self.steps[index - 1] + self.frameskip))
        if row is None:
            forecast_label = "Initial observation — no forecast yet"
        elif full:
            forecast_label = f"Forecast t={forecast_step} ({forecast_step / self.control_hz:.1f}s)"
        else:
            forecast_label = f"Forecast t={forecast_step}; Actual t={int(self.steps[index])}; partial stride ({stride}/{self.frameskip} actions)"
        event_step = None if self.result is None else self.result.get("intervention_step")
        return {
            "index": index, "step": int(self.steps[index]),
            "simulation_time_s": float(self.steps[index]) / self.control_hz,
            "forecast_label": forecast_label, "forecast_available": index > 0,
            "forecast_step": forecast_step,
            "actual_label": f"Actual t={int(self.steps[index])} ({self.steps[index] / self.control_hz:.1f}s)",
            "comparable": bool(row is not None and full),
            "prediction_error": None if row is None else row["prediction_error"],
            "alarm": False if row is None else row["alarm"],
            "success": False if row is None else row["success"],
            "intervention_applied": bool(event_step is not None and self.steps[index] > event_step),
            "applied_action_count": stride,
        }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_trace(path: Path, rows_path: Path | None = None) -> Trace:
    rows_path = rows_path or path.with_suffix(".json")
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in ("actual", "predicted", "goal", "steps")}
        if "predicted_steps" in source.files:
            arrays["predicted_steps"] = source["predicted_steps"]
        seed, policy = int(source["seed"]), str(source["policy"].item())
    rows = json.loads(rows_path.read_text())
    if not isinstance(rows, list):
        raise ValueError("trace JSON must be a list of control-step records")
    config_path = path.parent / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    result, condition = None, path.stem.removesuffix(f"_{seed}")
    episodes_path = path.parent / "episodes.jsonl"
    if episodes_path.exists():
        matches = []
        for line in episodes_path.read_text().splitlines():
            item = json.loads(line)
            if item.get("seed") == seed and item.get("policy") == policy and f"{item.get('condition')}_{seed}" == path.stem:
                matches.append(item)
        if len(matches) > 1:
            raise ValueError("ambiguous episode summary for this captured trace")
        if matches:
            result, condition = matches[0], matches[0]["condition"]
    # evaluate_control originally captured unshifted env.render(384). New runs
    # explicitly declare policy_rgb and capture the actual policy observation.
    capture_view = config.get("capture_view", config.get("args", {}).get("capture_view"))
    if capture_view is None:
        capture_view = "legacy_simulator_rgb" if config else "unspecified_rgb"
    provenance = {"trace_file": path.name, "trace_sha256": sha256(path),
                  "rows_file": rows_path.name, "rows_sha256": sha256(rows_path)}
    if config_path.exists():
        provenance.update(config_file=config_path.name, config_sha256=sha256(config_path),
                          source_run_complete=bool(config.get("complete", False)))
    trace = Trace(**arrays, rows=rows, seed=seed, policy=policy, condition=condition,
                  capture_view=capture_view, threshold=config.get("threshold"),
                  result=result, provenance=provenance)
    trace.validate()
    return trace


def contact_indices(trace: Trace, count: int) -> list[int]:
    """Keep endpoints, first alarm/event response, then evenly spaced records."""
    if count < 2:
        raise ValueError("contact frame count must be at least two")
    total = len(trace.steps)
    if total <= count:
        return list(range(total))
    selected = {0, total - 1}
    priority = []
    for field in ("alarm", "intervention_applied"):
        index = next((i for i in range(total) if trace.frame_metadata(i)[field]), None)
        if index is not None:
            priority.append(index)
    priority.extend(np.linspace(0, total - 1, count).round().astype(int).tolist())
    priority.extend(range(total))
    for index in priority:
        if len(selected) == count:
            break
        selected.add(index)
    return sorted(selected)


def png_data_url(array: np.ndarray) -> str:
    output = BytesIO()
    Image.fromarray(array).save(output, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def actual_view_label(trace: Trace) -> str:
    return {"policy_rgb": "Recorded policy observation",
            "legacy_simulator_rgb": "Recorded unshifted simulator view",
            "unspecified_rgb": "Recorded RGB; view source unspecified"}.get(
                trace.capture_view, f"Recorded view: {trace.capture_view}")


def load_font(size: int):
    for candidate in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_contact_sheet(trace: Trace, target: Path, indices: list[int], panel_size: int) -> None:
    gap, margin = 16, 24
    width = margin * 2 + panel_size * 3 + gap * 2
    row_height = panel_size + 94
    header_height, footer_height = 105, 54
    sheet = Image.new("RGB", (width, header_height + row_height * len(indices) + footer_height), "#eef2f7")
    draw = ImageDraw.Draw(sheet)
    title_font, font, small = load_font(22), load_font(14), load_font(12)
    draw.text((margin, 18), "World-model control | recorded trace", fill="#172238", font=title_font)
    outcome = "goal reached" if trace.rows[-1]["success"] else "goal not reached"
    draw.text((margin, 50), f"{trace.policy}  |  {trace.condition}  |  seed {trace.seed}  |  {outcome}", fill="#46546b", font=font)
    for column, label in enumerate(("GOAL", "MODEL FORECAST", "ACTUAL")):
        draw.text((margin + column * (panel_size + gap), 79), label, fill="#526078", font=font)
    for row_index, frame_index in enumerate(indices):
        meta = trace.frame_metadata(frame_index)
        y = header_height + row_index * row_height
        images = [trace.goal, trace.predicted[frame_index], trace.actual[frame_index]]
        for column, array in enumerate(images):
            x = margin + column * (panel_size + gap)
            if column == 1 and not meta["forecast_available"]:
                draw.rectangle((x, y, x + panel_size, y + panel_size), fill="#e0e6ee")
                draw.text((x + 18, y + panel_size // 2 - 12), "No forecast at step 0", fill="#526078", font=font)
            else:
                image = Image.fromarray(array).resize((panel_size, panel_size), Image.Resampling.LANCZOS)
                sheet.paste(image, (x, y))
        error = "not available" if meta["prediction_error"] is None else f'{meta["prediction_error"]:.6f}'
        alarm = "ALARM" if meta["alarm"] else "alarm: off"
        draw.text((margin, y + panel_size + 10),
                  f'Microstep {meta["step"]}  |  {meta["simulation_time_s"]:.1f}s simulated  |  forecast error {error}  |  {alarm}',
                  fill="#ad253b" if meta["alarm"] else "#172238", font=font)
        draw.text((margin, y + panel_size + 33), meta["forecast_label"].replace("—", "-"), fill="#46546b", font=small)
        draw.text((margin, y + panel_size + 54), meta["actual_label"] + " | " + actual_view_label(trace), fill="#46546b", font=small)
    footer_y = sheet.height - footer_height
    draw.text((margin, footer_y + 2), "Error is latent visual MSE, not pixel error. Playback omits planning latency.", fill="#46546b", font=small)
    draw.text((margin, footer_y + 21), "Frames are recorded outputs; display resize only. No generated or interpolated trajectory.", fill="#46546b", font=small)
    sheet.save(target)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en" translate="no"><head><meta charset="utf-8"><meta name="google" content="notranslate"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
:root{color-scheme:light;font-family:Inter,ui-sans-serif,system-ui,sans-serif;color:#19253b;background:#eef2f7}*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0}main{max-width:1440px;margin:auto;padding:36px 24px}h1{font-size:clamp(24px,3vw,40px);line-height:1.12;margin:10px 0 14px;letter-spacing:-.035em}p{line-height:1.6}.eyebrow{color:#3466bc;font-size:12px;font-weight:700;letter-spacing:.13em}.metadata{color:#546178;font-size:14px;margin-bottom:24px}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.panel{border:1px solid #dce3ee;border-radius:14px;overflow:hidden;background:white;min-width:0}.panel h2{font-size:15px;line-height:1.4;margin:0;padding:15px 16px;border-bottom:1px solid #e6eaf2}.image-wrap{position:relative;aspect-ratio:1;background:white}.panel img{display:block;width:100%;height:100%;object-fit:contain}.empty{position:absolute;inset:0;display:grid;place-items:center;background:#e4eaf2;color:#546178;text-align:center;padding:24px}.empty[hidden]{display:none}.caption{min-height:62px;margin:0;padding:12px 16px;font-size:12px;color:#546178;line-height:1.5}.controls{margin-top:20px;padding:20px;background:#fff;border:1px solid #dce3ee;border-radius:14px}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button,select{font:inherit;font-size:14px;border:1px solid #cbd5e4;border-radius:7px;padding:9px 14px;color:#19253b;background:#fff;cursor:pointer}button.primary{background:#255fb4;border-color:#255fb4;color:white}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #80aff2;outline-offset:3px}button:disabled{opacity:.45;cursor:default}.step{margin-left:auto;font-variant-numeric:tabular-nums;font-weight:650}input[type=range]{display:block;width:100%;accent-color:#255fb4;margin:22px 0 16px}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.metric{background:#f4f6fa;padding:14px;border-radius:9px;min-width:0}.metric span{display:block;color:#647086;font-size:11px;text-transform:uppercase;letter-spacing:.07em}.metric strong{display:block;font-size:18px;margin-top:6px;overflow-wrap:anywhere}.metric.alarm{background:#ffe6eb;color:#a3253b}.note{font-size:13px;color:#546178;max-width:1100px}.badge{display:inline-block;padding:4px 9px;border-radius:5px;background:#e5ecf8;color:#355782;font-size:12px}.details{margin-top:20px;padding:16px 18px;background:#e8edf5;border-radius:10px;font-size:12px;line-height:1.7;overflow-wrap:anywhere}.details summary{cursor:pointer;font-weight:650}.details code{font-size:11px}.links{font-size:13px;margin-top:16px}a{color:#255fb4}@media(max-width:780px){main{padding:24px 14px}.panels{gap:9px}.panel h2{padding:10px 8px;font-size:12px}.caption{padding:8px;font-size:10px;min-height:75px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.step{margin-left:0}.controls{padding:14px}.empty{font-size:11px;padding:8px}}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body><main>
<div class="eyebrow">RECORDED CLOSED-LOOP CONTROL</div><h1>__TITLE__</h1>
<div class="metadata" id="metadata"></div>
<div class="panels">
<section class="panel"><h2>Goal</h2><div class="image-wrap"><img id="goal" alt="Recorded image goal"></div><p class="caption">The image goal supplied to the planner.</p></section>
<section class="panel"><h2>Model forecast</h2><div class="image-wrap"><img id="forecast" alt="Decoded model forecast"><div class="empty" id="forecast-empty">Initial observation<br>No forecast yet</div></div><p class="caption" id="forecast-caption"></p></section>
<section class="panel"><h2>Actual</h2><div class="image-wrap"><img id="actual" alt="Recorded actual environment frame"></div><p class="caption" id="actual-caption"></p></section>
</div>
<section class="controls" aria-label="Trace playback controls"><div class="toolbar">
<button class="primary" id="play" type="button">Play trace</button><button id="prev" type="button" aria-label="Previous recorded frame">Previous</button><button id="next" type="button" aria-label="Next recorded frame">Next</button>
<label>Speed <select id="speed" aria-label="Playback speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label><div class="step" id="step"></div></div>
<input id="scrub" type="range" min="0" step="1" value="0" aria-label="Recorded frame">
<div class="metrics"><div class="metric"><span>Forecast error · latent MSE</span><strong id="error"></strong></div><div class="metric" id="alarm-box"><span>Residual alarm</span><strong id="alarm"></strong></div><div class="metric"><span>Recorded goal success</span><strong id="success"></strong></div><div class="metric"><span>External intervention</span><strong id="intervention"></strong></div></div>
</section>
<p class="note">The three panels show the RGB goal, a decoded latent-model forecast, and the actual recorded observation. The learned model controlled a real physics simulation; this page replays that recorded run. Forecast error is measured in visual latent space, not between displayed pixels. A partial action stride has no comparable error. Playback speed is only a viewing setting: it does not represent measured model-planning latency or real-time robot speed. Playback uses simulation time, omits planning latency, and never interpolates frames.</p>
<p class="note" id="view-note"></p><p class="note" id="threshold-note"></p>
<div class="links"><a href="contact-sheet.png">Open contact sheet</a> · <a href="render-manifest.json">View provenance</a></div>
<details class="details"><summary>Source and display provenance</summary><div id="provenance"></div></details>
</main><script>
const data=__DATA__;let index=0,playing=false,timer=null;const byId=id=>document.getElementById(id);
byId('goal').src=data.goal;byId('metadata').textContent=`${data.policy} · ${data.condition} · seed ${data.seed} · ${data.frames.length} recorded frames`;
byId('actual-caption').textContent=data.actual_view_label;byId('scrub').max=data.frames.length-1;
byId('view-note').textContent=data.view_note;byId('threshold-note').textContent=data.threshold===null?'No calibrated residual alarm threshold was attached to this run.':`Recorded alarm threshold: ${data.threshold.toFixed(6)}. Alarm flags come from the evaluation trace; the viewer does not recompute them.`;
for(const [key,value] of Object.entries(data.provenance)){const line=document.createElement('div');line.textContent=`${key}: ${value}`;byId('provenance').appendChild(line);}
function draw(){const f=data.frames[index];byId('actual').src=f.actual;byId('forecast').src=f.predicted;byId('forecast-empty').hidden=f.forecast_available;byId('forecast').hidden=!f.forecast_available;byId('forecast-caption').textContent=f.forecast_label;byId('actual-caption').textContent=f.actual_label+' · '+data.actual_view_label;byId('step').textContent=`Microstep ${f.step} · ${f.simulation_time_s.toFixed(1)}s simulated`;byId('scrub').value=index;byId('scrub').setAttribute('aria-valuetext',`Microstep ${f.step}`);byId('error').textContent=f.prediction_error===null?'Not available':f.prediction_error.toFixed(6);byId('alarm').textContent=f.alarm?'ALARM':'Off';byId('alarm-box').classList.toggle('alarm',f.alarm);byId('success').textContent=f.success?'Reached':'Not reached';byId('intervention').textContent=f.intervention_applied?'Applied':'Not applied';byId('prev').disabled=index===0;byId('next').disabled=index===data.frames.length-1;}
function pause(){playing=false;clearTimeout(timer);byId('play').textContent=index===data.frames.length-1?'Replay trace':'Play trace';}
function schedule(){if(!playing)return;if(index===data.frames.length-1){pause();return;}const duration=(data.frames[index+1].step-data.frames[index].step)/data.control_hz*1000/Number(byId('speed').value);timer=setTimeout(()=>{index++;draw();schedule();},duration);}
byId('play').addEventListener('click',()=>{if(playing){pause();return;}if(index===data.frames.length-1)index=0;playing=true;byId('play').textContent='Pause';draw();schedule();});
byId('prev').addEventListener('click',()=>{pause();index=Math.max(0,index-1);draw();});byId('next').addEventListener('click',()=>{pause();index=Math.min(data.frames.length-1,index+1);draw();});
byId('scrub').addEventListener('input',event=>{pause();index=Number(event.target.value);draw();});byId('speed').addEventListener('change',()=>{clearTimeout(timer);schedule();});document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});draw();
</script></body></html>'''


def render_html(trace: Trace, target: Path, title: str) -> None:
    frames = []
    for index in range(len(trace.steps)):
        frames.append({**trace.frame_metadata(index), "actual": png_data_url(trace.actual[index]),
                       "predicted": png_data_url(trace.predicted[index])})
    view_note = "Actual frames are the RGB observations supplied to the policy, including any recorded camera shift."
    if trace.capture_view == "legacy_simulator_rgb":
        view_note = "This legacy trace records the unshifted simulator view in Actual. For camera-shift episodes, that image differs from the shifted observation used by the policy and residual metric."
    elif trace.capture_view != "policy_rgb":
        view_note = "The run does not declare whether captured RGB includes sensor perturbations. The viewer preserves the recorded frames."
    data = {"frames": frames, "goal": png_data_url(trace.goal), "policy": trace.policy,
            "condition": trace.condition, "seed": trace.seed, "threshold": trace.threshold,
            "control_hz": trace.control_hz, "actual_view_label": actual_view_label(trace),
            "view_note": view_note, "provenance": trace.provenance}
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("</", "<\\/")
    document = HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload)
    target.write_text(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="captured evaluate_control NPZ")
    parser.add_argument("--rows", type=Path, help="matching JSON; defaults to same basename")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--title", default="Prediction meets physical feedback")
    parser.add_argument("--contact-frames", type=int, default=6)
    parser.add_argument("--panel-size", type=int, default=280)
    args = parser.parse_args()
    if args.panel_size < 224 or args.panel_size > 512:
        parser.error("panel-size must be between 224 and 512")
    if args.contact_frames < 2:
        parser.error("contact-frames must be at least two")
    trace = load_trace(args.trace, args.rows)
    indices = contact_indices(trace, args.contact_frames)
    args.out.mkdir(parents=True, exist_ok=False)
    draw_contact_sheet(trace, args.out / "contact-sheet.png", indices, args.panel_size)
    render_html(trace, args.out / "index.html", args.title)
    manifest = {"schema": "recorded_control_demo_v1", "source": trace.provenance,
                "policy": trace.policy, "condition": trace.condition, "seed": trace.seed,
                "capture_view": trace.capture_view, "frames": len(trace.steps),
                "renderer_source_sha256": sha256(Path(__file__)),
                "episode_success": trace.rows[-1]["success"],
                "actual_frame_shape": list(trace.actual.shape[1:]),
                "predicted_frame_shape": list(trace.predicted.shape[1:]),
                "control_hz": trace.control_hz, "model_frameskip": trace.frameskip,
                "contact_frame_indices": indices,
                "contact_steps": [int(trace.steps[i]) for i in indices],
                "contact_selection": "endpoints, first alarm, first intervention response, then evenly spaced records",
                "temporal_interpolation": False, "planning_latency_in_playback": False,
                "initial_forecast_hidden": True, "forecast_error_metric": "visual_latent_mse",
                "forecast_timing": "explicit prediction_step/predicted_steps when present; otherwise previous actual step + 5",
                "output_sha256": {name: sha256(args.out / name) for name in ("contact-sheet.png", "index.html")}}
    (args.out / "render-manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.out), "frames": len(trace.steps), "contact_steps": manifest["contact_steps"]}))


if __name__ == "__main__":
    main()
