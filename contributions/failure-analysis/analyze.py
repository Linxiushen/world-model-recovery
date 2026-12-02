"""Post hoc descriptive analysis of recorded terminal motion, never policy input."""
from pathlib import Path
import hashlib
import json
import math
import statistics

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/2026-12-01/final'
OUT=ROOT/'results/2026-12-01/failure-analysis'
SPECS=['frozen_mpc']+[f'{p}_seed{s}' for s in range(3) for p in ['adapted_mpc','residual_mpc']]
CONDITIONS=['clean','block_shift','camera_shift']
source_hashes={}
groups=[];cases=[]
for name in SPECS:
    run=BASE/name
    config=json.loads((run/'config.json').read_text())
    if config.get('complete') is not True:raise ValueError(f'Incomplete run: {name}')
    epfile=run/'episodes.jsonl'
    rows=[json.loads(x) for x in epfile.read_text().splitlines() if x.strip()]
    keys={(r['seed'],r['condition']) for r in rows}
    expected={(s,c) for s in range(10000,10030) for c in CONDITIONS}
    if len(rows)!=90 or keys!=expected:raise ValueError(f'Incomplete/duplicate panel: {name}')
    for file in (epfile,run/'config.json'):
        source_hashes[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
    threshold=None
    if name.startswith('residual_'):
        calibration=ROOT/f'models/seed{rows[0]["model_seed"]}/calibration-fp16.json'
        threshold=json.loads(calibration.read_text())['visual_residual_threshold']
        source_hashes[str(calibration.relative_to(ROOT))]=hashlib.sha256(calibration.read_bytes()).hexdigest()
    per=[]
    for row in rows:
        file=run/f'{row["condition"]}_{row["seed"]}.json'
        trace=json.loads(file.read_text());source_hashes[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
        end=trace[-3:]
        # A zero applied action is observable; its cause (optimizer choice vs
        # boundary clipping) cannot be identified from this field alone.
        terminal_zero=len(end)==3 and all(len(t['applied_actions'])==5 and all(math.hypot(*a)<=1e-9 for a in t['applied_actions']) for t in end)
        last=row['prediction_errors'][-1] if row.get('prediction_errors') else None
        item={'run':name,'condition':row['condition'],'seed':row['seed'],'success':row['success'],
              'last_15_applied_actions_zero':terminal_zero,'last_prediction_error':last,
              'calibrated_threshold':threshold,
              'last_residual_below_threshold':None if threshold is None or last is None else last<=threshold,
              'alarm_count':row['rejections'],'last_three_alarm_flags':[t['alarm'] for t in end],
              'final_position_error':row['final_position_error'],'final_angle_error':row['final_angle_error']}
        per.append(item);cases.append(item)
    for condition in CONDITIONS:
        selected=[r for r in per if r['condition']==condition];failed=[r for r in selected if not r['success']]
        groups.append({'run':name,'condition':condition,'assigned':len(selected),'failures':len(failed),
           'failed_with_last_15_applied_actions_zero':sum(r['last_15_applied_actions_zero'] for r in failed),
           'failed_with_last_residual_below_threshold':None if threshold is None else sum(r['last_residual_below_threshold'] is True for r in failed),
           'episodes_with_alarm':sum(r['alarm_count']>0 for r in selected),
           'alarms_total':sum(r['alarm_count'] for r in selected)})
OUT.mkdir(exist_ok=False)
report={'schema':'posthoc_terminal_motion_diagnostic_v1','complete':True,'post_hoc':True,
 'scope':'Descriptive recorded-action analysis after freeze; no changes to primary scores, controls or example selection. Terminal behavior does not identify the cause of failure.',
 'zero_definition':'All 15 actually applied actions in the final three full chunks have Euclidean norm <=1e-9. Can reflect clipping; not proof of intended zero commands.',
 'residual_limitation':'A residual below threshold is not a task-progress guarantee. Alarm eligibility additionally depends on available history; reported below-threshold counts are descriptive, not alarm implementation faults.',
 'groups':groups,'inputs_sha256':source_hashes,'analyzer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
(OUT/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in cases))
lines=['# Post hoc terminal-motion diagnostic','',report['scope'],'',report['zero_definition'],'',report['residual_limitation'],'', '| Run | Condition | Failures / assigned | Failures with zero final 15 applied actions | Failures ending below alarm threshold | Episodes with alarms |', '|---|---|---:|---:|---:|---:|']
for r in groups:
    lines.append(f"| {r['run']} | {r['condition']} | {r['failures']}/{r['assigned']} | {r['failed_with_last_15_applied_actions_zero']} | {r['failed_with_last_residual_below_threshold']} | {r['episodes_with_alarm']} |")
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'complete':True,'episodes':len(cases),'out':str(OUT)}))
