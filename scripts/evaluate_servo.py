"""Observable pusher-only baseline: no world model, object pose or reference actions."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from wm_recovery.environment import Disturbance
from wm_recovery.tasks import load_task
from wm_recovery.provenance import sha256, verify_frozen_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--conditions', nargs='+', default=['clean','block_shift','camera_shift'])
    p.add_argument('--horizon', type=int, default=75)
    p.add_argument('--gain', type=float, default=.25)
    p.add_argument('--disturbance-step', type=int, default=0)
    p.add_argument('--shift-pixels', type=float, default=35.)
    p.add_argument('--camera-pixels', type=float, default=4.)
    args=p.parse_args()
    manifest=json.loads((args.tasks/'manifest.json').read_text())
    if manifest.get('complete') is not True: raise ValueError('incomplete tasks')
    root=Path(__file__).resolve().parents[1]
    freeze_sha=verify_frozen_run(manifest,args,root)
    args.out.mkdir(parents=True,exist_ok=False)
    config={'args':{k:(str(v.resolve().relative_to(root)) if v.resolve().is_relative_to(root) else str(v.resolve())) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'policy':'pusher_servo','adaptation':None,'complete':False,
            'freeze_sha256':freeze_sha,'episodes_expected':len(manifest['seeds'])*len(args.conditions),
            'source_hashes':{str(p.relative_to(root)):sha256(p) for folder in ('scripts','wm_recovery','integrations') for p in (root/folder).rglob('*.py')},
            'task_manifest_sha256':hashlib.sha256((args.tasks/'manifest.json').read_bytes()).hexdigest(),
            'note':'Pusher-proprioception-only baseline. No learned dynamics or object state.'}
    (args.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    with (args.out/'episodes.jsonl').open('w') as stream:
        for entry in manifest['tasks']:
            path=args.tasks/entry['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']: raise ValueError('task hash mismatch')
            task=load_task(path); inputs=task.policy_inputs()
            for condition in args.conditions:
                event=Disturbance() if condition=='clean' else Disturbance(kind=condition,step=args.disturbance_step,
                    offset=(args.shift_pixels if condition=='block_shift' else args.camera_pixels,0.))
                started=perf_counter(); maximum=0.; success=False; event_step=None; observed=False; disturbance_event=None; actual_shift_pixels=None
                with task.restore(episode_horizon=args.horizon,disturbance=event) as env:
                    obs={'proprio':inputs['history_proprio'][-1]}
                    for step in range(args.horizon):
                        action=np.clip(args.gain*(inputs['goal_proprio'][:2]-obs['proprio'][:2])/100,-.45,.45)
                        obs,_,_,truncated,info=env.step(action)
                        maximum=max(maximum,info['coverage']); success=bool(info['goal_success'])
                        if info['disturbance'] is not None:
                            event_step=step; d=info['disturbance']; disturbance_event=dict(d)
                            if d['kind']=='block_shift': actual_shift_pixels=float(np.linalg.norm(d['applied_offset']))
                            observed=bool(d['kind']=='camera_shift' or np.linalg.norm(np.asarray(d['after_pose'][:2])-d['before_pose'][:2])>.01)
                        if success or truncated: break
                    truth=env.telemetry()
                row={'policy':'pusher_servo','model_seed':None,'seed':task.seed,'condition':condition,'split':task.split,
                     'success_metric':'dino_pose_goal','success':success,'steps':step+1,
                     'final_coverage':truth['coverage'],'max_coverage':maximum,'planning_calls':0,'model_calls':0,
                     'model_rollouts':0,'planning_time_s':0.,'elapsed_s':perf_counter()-started,
                     'intervention_step':event_step,'observed_disturbance':observed,'rejections':0,
                     'disturbance_event':disturbance_event,'actual_shift_pixels':actual_shift_pixels,
                     'prediction_errors':[],'final_position_error':truth['position_error'],'final_angle_error':truth['angle_error']}
                stream.write(json.dumps(row)+'\n');stream.flush()
                print(json.dumps({k:row[k] for k in ('seed','condition','success','final_position_error')}),flush=True)
    config['complete']=True
    (args.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__': main()
