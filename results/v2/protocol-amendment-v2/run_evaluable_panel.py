"""Explicit pre-model-evaluation amendment: all 29 constructible tasks, no replacement.

The original 30-assignment freeze and incomplete generation manifest remain
unchanged. This independent runner is pinned by amendment.json, not added to
or monkey-patched into the original frozen source inventory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from wm_recovery.provenance import (checked_model_identity, project_path, resolve_project_path,
    resolve_freeze_path, sha256, validate_adapter_inference)
from wm_recovery.provenance_v2 import (FINAL_SEEDS_V2, _check_sources, _check_adapters,
    validate_freeze_v2)

ORIGINAL_FREEZE_SHA256 = "c50122646aa78b8bb8e167a52f158702e637109061b4230f9621ad86789ec9f4"
SPLIT = "final_v2_evaluable"
CAPTURE_SEEDS = [20000, 20001, 20002]
METRICS = tuple(f"step{step}_{metric}" for step in (1, 2)
                for metric in ("visual_mse", "moving_patch_mse", "proprio_mse")) + ("total_loss",)
GENERATION_SOURCES = ("scripts/build_tasks.py", "scripts/collect_data.py", "wm_recovery/tasks.py", "wm_recovery/environment.py")


def validate_generation(manifest, tasks, frozen):
    """Accept every recorded verified task; require a fully evidenced absence."""
    tasks = Path(tasks)
    if (manifest.get("split") != "final_v2" or manifest.get("complete") is not False
            or manifest.get("seeds") != FINAL_SEEDS_V2 or manifest.get("failed_seeds") != [20021]):
        raise ValueError("amendment requires the original 30 assignments with only generation failure 20021")
    if (manifest.get("size") != frozen["base_identity"]["image_size"]
            or manifest.get("selection_uses_model_predictions") is not False
            or manifest.get("source_hashes") != {k:frozen["source_hashes"][k] for k in GENERATION_SOURCES}):
        raise ValueError("generation contract or source hashes differ from original freeze")
    entries = manifest.get("tasks", [])
    if len(entries) != 30 or sorted(item.get("seed", -1) for item in entries) != FINAL_SEEDS_V2:
        raise ValueError("each assigned seed must have exactly one generation record")
    eligible, failures, files = [], [], set()
    for item in entries:
        canonical = f"task_{item['seed']:06d}.npz"
        if item.get("status") == "verified":
            if item.get("file") != canonical or sha256(tasks/canonical) != item.get("sha256"):
                raise ValueError("verified task file changed or has a noncanonical name")
            if not all(item.get(key) is True for key in ("exact_prefix_replay", "exact_reference_replay", "reference_goal_success")):
                raise ValueError("verified task lacks successful reference verification")
            eligible.append(item["seed"]); files.add(canonical)
        elif item.get("status") == "failed":
            candidates = item.get("candidates", [])
            counts = Counter(c.get("rejection") for c in candidates)
            if (item.get("file") is not None or (tasks/canonical).exists() or not candidates
                    or None in counts or "" in counts or dict(counts) != item.get("rejected")
                    or len(candidates) != item.get("candidates_examined")
                    or len(candidates) != item.get("rejected_candidates")):
                raise ValueError("failed seed requires no NPZ and a complete rejection log")
            failures.append(item["seed"])
        else:
            raise ValueError("unknown generation status")
    if failures != [20021] or sorted(eligible) != [s for s in FINAL_SEEDS_V2 if s != 20021]:
        raise ValueError("eligible panel must include every and only the 29 verified tasks")
    if {p.name for p in tasks.glob('task_*.npz')} != files:
        raise ValueError("task directory inventory differs from original generation manifest")
    return sorted(eligible), failures


def checked_inputs(freeze_path, tasks, root):
    freeze_path, tasks, root = Path(freeze_path), Path(tasks), Path(root)
    if sha256(freeze_path) != ORIGINAL_FREEZE_SHA256:
        raise ValueError("original freeze digest changed")
    frozen = validate_freeze_v2(json.loads(freeze_path.read_text()))
    _check_sources(frozen, root); _check_adapters(frozen, root)
    manifest = json.loads((tasks/'manifest.json').read_text())
    binding = manifest.get('freeze_manifest', {})
    if binding.get('sha256') != ORIGINAL_FREEZE_SHA256 or sha256(resolve_freeze_path(binding, root)) != ORIGINAL_FREEZE_SHA256:
        raise ValueError("generation manifest does not bind the original freeze")
    eligible, failed = validate_generation(manifest, tasks, frozen)
    return frozen, manifest, eligible, failed


def create_amendment(freeze_path, tasks, destination, *, root=ROOT):
    destination, root = Path(destination), Path(root)
    if destination.exists():
        raise FileExistsError("amendment already exists; it is immutable")
    forbidden = [root/'results/v2/heldout-forecasts.json', root/'results/v2/final-runs',
                 destination.parent/'forecasts.json', destination.parent/'forecasts.observations.npz',
                 destination.parent/'control']
    if any(p.is_file() or (p.is_dir() and any(p.rglob('*'))) for p in forbidden):
        raise ValueError("amendment must be created before any original or amended model outputs")
    frozen, manifest, eligible, failed = checked_inputs(freeze_path, tasks, root)
    amendment = {
        'schema':'world_model_control_v2_generation_missingness_amendment_v1', 'complete':True,
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'original_freeze':project_path(freeze_path, root), 'original_freeze_sha256':sha256(freeze_path),
        'original_generation_directory':project_path(tasks, root),
        'original_generation_manifest_sha256':sha256(Path(tasks)/'manifest.json'),
        'runner':project_path(Path(__file__), root), 'runner_sha256':sha256(__file__),
        'original_split':'final_v2', 'split':SPLIT, 'assigned_seeds':FINAL_SEEDS_V2,
        'eligible_seeds':eligible, 'generation_failed':failed, 'assigned_count':30, 'evaluated_count':29,
        'estimand':'Success among all 29 tasks constructible under the original frozen task generator. Report successes/29, plus 1/30 generation missingness; do not count the ungenerated task as a model failure.',
        'selection':'All and only original verified tasks, identical for both models; no task replacement, new seed, model tuning, planner change, or inference-dependent exclusion.',
        'timing':'Created after task-generation failure but before any held-out prediction or controller output. Original freeze and failed manifest preserved byte-for-byte.',
        'pre_model_outputs_absent':True, 'capture_seeds':CAPTURE_SEEDS,
        'variants':frozen['variants'], 'base_identity':frozen['base_identity'],
        'original_source_hashes':frozen['source_hashes'],
        'prediction_protocol':{**frozen['auxiliary_prediction_evaluation'], 'split':SPLIT,
            'task_count':29, 'assigned_task_count':30, 'all_final_seeds_required':False,
            'all_original_verified_seeds_required':True},
        'limitations':['Conditional 29-task estimand replaces the infeasible original full30 estimand.',
            'The missing task may differ systematically; no claim about its model outcome.',
            'One local training seed; nominal task bootstrap and exact paired tests without multiplicity correction.'],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        stream.write(json.dumps(amendment, indent=2, allow_nan=False)+'\n')
    return amendment


def verify_amendment(path, *, root=ROOT):
    path, root = Path(path), Path(root)
    a = json.loads(path.read_text())
    if (a.get('schema') != 'world_model_control_v2_generation_missingness_amendment_v1'
            or a.get('complete') is not True or a.get('split') != SPLIT
            or a.get('pre_model_outputs_absent') is not True
            or a.get('runner_sha256') != sha256(__file__)
            or a.get('original_freeze_sha256') != ORIGINAL_FREEZE_SHA256):
        raise ValueError('amendment identity or pinned runner changed')
    freeze = resolve_project_path(a['original_freeze'], root)
    tasks = resolve_project_path(a['original_generation_directory'], root)
    frozen, manifest, eligible, failed = checked_inputs(freeze, tasks, root)
    if (sha256(tasks/'manifest.json') != a.get('original_generation_manifest_sha256')
            or a.get('assigned_seeds') != FINAL_SEEDS_V2 or a.get('eligible_seeds') != eligible
            or a.get('generation_failed') != failed or a.get('variants') != frozen['variants']
            or a.get('base_identity') != frozen['base_identity']
            or a.get('original_source_hashes') != frozen['source_hashes']
            or a.get('capture_seeds') != CAPTURE_SEEDS or a.get('assigned_count') != 30 or a.get('evaluated_count') != 29):
        raise ValueError('amendment panel, model, settings, or original evidence changed')
    expected = {**frozen['auxiliary_prediction_evaluation'], 'split':SPLIT,'task_count':29,
                'assigned_task_count':30,'all_final_seeds_required':False,'all_original_verified_seeds_required':True}
    if a.get('prediction_protocol') != expected:
        raise ValueError('amended forecast protocol changed')
    return a, frozen, manifest, tasks


def load_tasks(a, directory):
    from wm_recovery.tasks import load_task
    tasks = [load_task(Path(directory)/f'task_{seed:06d}.npz') for seed in a['eligible_seeds']]
    if any(task.seed != seed or task.split != 'final_v2' for seed,task in zip(a['eligible_seeds'],tasks)):
        raise ValueError('task payload differs from original assignment')
    return tasks


def check_runtime(metadata, frozen):
    if (checked_model_identity(metadata) != frozen['base_identity']
            or metadata.get('source_files_sha256') != frozen['upstream_source_hashes']
            or any(metadata.get(k) != frozen[k] for k in ('attention_backend','attention_implementation_sha256'))):
        raise ValueError('runtime base/encoder/attention differs from original freeze')


def load_model(frozen, variant, device, root, *, fp32=False):
    import torch
    from integrations.dino_wm import DinoWM
    from wm_recovery.adaptation import load_adapter, merge_lora_for_inference
    wm = DinoWM(device=device, attention_backend=frozen['attention_backend'])
    check_runtime(wm.metadata, frozen)
    metadata, layers = None, []
    if variant['adapter']:
        path = resolve_project_path(variant['adapter'],root)
        metadata = load_adapter(wm.model.predictor,path,wm.metadata['checkpoint_sha256'])
        if sha256(path) != variant['adapter_sha256'] or metadata != variant['adaptation']:
            raise ValueError('loaded adapter differs from original freeze')
        layers = merge_lora_for_inference(wm.model.predictor)
        validate_adapter_inference(metadata,bool(layers),layers)
    wm.model.eval()
    wm.model.requires_grad_(False)
    if fp32:
        wm.model.float()
        if any(p.is_floating_point() and p.dtype != torch.float32 for p in wm.model.parameters()):
            raise ValueError('forecast model must be FP32')
    return wm, metadata, layers


def forecast_summary(rows, names, eligible, protocol):
    if [r['seed'] for r in rows] != eligible or any(set(r['metrics']) != set(names) for r in rows):
        raise ValueError('forecasts must cover all common eligible tasks and variants')
    arrays = {}
    for name in names:
        if any(set(row['metrics'][name]) != set(METRICS) for row in rows):
            raise ValueError('forecast metric inventory mismatch')
        arrays[name] = np.asarray([[r['metrics'][name][k] for k in METRICS] for r in rows],dtype=float)
        if not np.isfinite(arrays[name]).all() or (arrays[name]<0).any():
            raise ValueError('forecast metrics must be finite nonnegative')
    rng=np.random.default_rng(protocol['bootstrap_seed'])
    draws=rng.integers(len(rows),size=(protocol['bootstrap_draws'],len(rows)))
    def stats(v):
        estimates=v[draws].mean(1)
        return {k:{'mean':float(v[:,i].mean()),'nominal_95ci':np.quantile(estimates[:,i],[.025,.975]).tolist()} for i,k in enumerate(METRICS)}
    return {'n_tasks':len(rows),'assigned_tasks':30,'generation_failed':[20021],
            'means':{n:stats(v) for n,v in arrays.items()},
            'paired_differences':[{'left':l,'right':r,'difference_definition':'left minus right; negative favors left',
                                  'metrics':stats(arrays[l]-arrays[r])} for l,r in itertools.combinations(names,2)],
            'bootstrap_unit':'task','bootstrap_draws':protocol['bootstrap_draws'],'bootstrap_seed':protocol['bootstrap_seed'],
            'uncertainty':'Conditional on all29 constructible tasks; paired task percentile bootstrap, nominal without multiplicity correction. Missing assignment is not a model failure.'}


def run_forecasts(amendment_path, *, device='mps', root=ROOT):
    import torch
    from scripts.evaluate_task_forecasts import collect_reference, encode_reference
    from scripts.train_rollout_adapter import prediction_errors
    a,frozen,manifest,directory=verify_amendment(amendment_path,root=root)
    out=Path(amendment_path).parent/'forecasts.json'; sidecar=out.with_suffix('.observations.npz')
    if out.exists() or sidecar.exists(): raise FileExistsError('forecast output already exists; preserved')
    tasks=load_tasks(a,directory); started=perf_counter()
    report={'schema':'heldout_evaluable_task_forecasts_v1','complete':False,'split':SPLIT,'original_split':'final_v2',
            'amendment_sha256':sha256(amendment_path),'original_freeze_sha256':ORIGINAL_FREEZE_SHA256,
            'original_generation_manifest_sha256':a['original_generation_manifest_sha256'],
            'assigned_seeds':FINAL_SEEDS_V2,'seeds':a['eligible_seeds'],'generation_failed':a['generation_failed'],
            'protocol':a['prediction_protocol'],'source_hashes':frozen['source_hashes'],'runner_sha256':a['runner_sha256'],
            'device':device,'variants':{},'tasks':[],'estimand':a['estimand']}
    with out.open('x') as stream: stream.write(json.dumps(report,indent=2)+'\n')
    raw,encoded=[],[]
    for index,(name,variant) in enumerate(frozen['variants'].items()):
        wm,metadata,layers=load_model(frozen,variant,device,root,fp32=True)
        if index==0:
            for task in tasks:
                values=collect_reference(task); raw.append(values); encoded.append(encode_reference(wm,values))
                report['tasks'].append({'seed':task.seed,'metrics':{}})
            with sidecar.open('xb') as stream:
                np.savez_compressed(stream,seeds=np.asarray(a['eligible_seeds']),target_microsteps=np.asarray([5,10]),
                                    **{k:np.stack([item[k] for item in raw]) for k in raw[0]})
            report['observations']={'file':sidecar.name,'sha256':sha256(sidecar),
                'arrays':{k:list(np.stack([item[k] for item in raw]).shape) for k in raw[0]}}
            del raw
        report['variants'][name]={'base':wm.metadata,'adapter_sha256':variant['adapter_sha256'],'adaptation':metadata,
            'adapter_merged_for_inference':bool(layers),'merged_lora_layers':layers,'predictor_precision':'fp32'}
        with torch.no_grad():
            for row,(observed,target,actions) in zip(report['tasks'],encoded):
                obs={k:v.to(wm.device) for k,v in observed.items()}; truth={k:v.to(wm.device) for k,v in target.items()}
                errors=prediction_errors(wm,obs,truth,actions.to(wm.device))
                if set(errors)!=set(METRICS) or any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in errors.values()):
                    raise ValueError('invalid FP32 forecast metric')
                row['metrics'][name]={k:float(v.item()) for k,v in errors.items()}
        out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); del wm
        print(json.dumps({'forecast_variant':name,'tasks':len(tasks),'elapsed_s':perf_counter()-started}),flush=True)
    report['summary']=forecast_summary(report['tasks'],list(frozen['variants']),a['eligible_seeds'],a['prediction_protocol'])
    verify_amendment(amendment_path,root=root)
    if sha256(amendment_path)!=report['amendment_sha256']: raise ValueError('amendment changed during forecasts')
    if sha256(sidecar)!=report['observations']['sha256']: raise ValueError('forecast observations changed')
    report.update(complete=True,elapsed_s=perf_counter()-started)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def control_args(a, variant, name, directory, out, device, root):
    return SimpleNamespace(**variant['evaluation'],tasks=directory,out=out,
        adapter=resolve_project_path(variant['adapter'],root) if variant['adapter'] else None,
        policy=variant['policy'],model_seed=variant['model_seed'],calibration=None,experiment_variant=name,
        capture_seeds=','.join(map(str,CAPTURE_SEEDS)),device=device,seeds=','.join(map(str,a['eligible_seeds'])))


def audit_control_rows(rows, a, variant):
    expected={(s,c) for s in a['eligible_seeds'] for c in variant['evaluation']['conditions']}
    keys=[(r['seed'],r['condition']) for r in rows]
    if len(keys)!=len(expected) or set(keys)!=expected: raise ValueError('control rows must cover exactly all29 eligible tasks/conditions')
    for r in rows:
        if (r.get('split')!=SPLIT or r.get('original_split')!='final_v2' or type(r.get('success')) is not bool
                or r.get('policy')!=variant['policy'] or r.get('model_seed')!=variant['model_seed']
                or r.get('success_metric')!='dino_pose_goal' or not 0<r['steps']<=variant['evaluation']['horizon']):
            raise ValueError('control row identity differs from amended estimand or frozen method')
        for key in ('final_position_error','final_angle_error','planning_time_s'):
            if not np.isfinite(r[key]) or r[key]<0: raise ValueError('invalid control metric')


def run_control(amendment_path, *, device='mps', root=ROOT):
    from scripts.evaluate_control import run_episode
    a,frozen,manifest,directory=verify_amendment(amendment_path,root=root)
    output=Path(amendment_path).parent/'control'
    if output.exists(): raise FileExistsError('control output exists; incomplete or complete evidence is preserved')
    output.mkdir(); tasks=load_tasks(a,directory)
    for name,variant in frozen['variants'].items():
        out=output/name; out.mkdir()
        wm,metadata,layers=load_model(frozen,variant,device,root)
        args=control_args(a,variant,name,directory,out,device,root)
        config={'schema':'amended_evaluable_control_run_v1','complete':False,'split':SPLIT,'original_split':'final_v2',
            'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'base':wm.metadata,'adaptation':metadata,'adapter_sha256':variant['adapter_sha256'],
            'capture_view':'policy_rgb',
            'adapter_merged_for_inference':bool(layers),'merged_lora_layers':layers,
            'source_hashes':{k:v for k,v in frozen['source_hashes'].items() if k.endswith('.py') and Path(k).parts[0] in {'scripts','wm_recovery','integrations'}},
            'runner_sha256':a['runner_sha256'],'freeze_sha256':ORIGINAL_FREEZE_SHA256,
            'task_manifest_sha256':a['original_generation_manifest_sha256'],'amendment_sha256':sha256(amendment_path),
            'assigned_seeds':FINAL_SEEDS_V2,'eligible_seeds':a['eligible_seeds'],'generation_failed':a['generation_failed'],
            'estimand':a['estimand'],'episodes_expected':len(tasks)*len(args.conditions)}
        (out/'config.json').write_text(json.dumps(config,indent=2)+'\n'); completed=[]
        with (out/'episodes.jsonl').open('x') as stream:
            for task in tasks:
                for condition in args.conditions:
                    result,rows,actual,predictions=run_episode(task,wm,args,condition,threshold=None)
                    result['original_split']=result['split']; result['split']=SPLIT
                    result['experiment_variant']=name; completed.append(result)
                    stream.write(json.dumps(result,allow_nan=False)+'\n'); stream.flush()
                    stem=f'{condition}_{task.seed}'
                    (out/(stem+'.json')).write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
                    if actual:
                        np.savez_compressed(out/(stem+'.npz'),actual=np.asarray(actual),predicted=np.asarray(predictions),
                            goal=task.policy_inputs()['goal_rgb'],steps=np.array([0]+[r['step'] for r in rows]),
                            predicted_steps=np.array([0]+[r['prediction_step'] for r in rows]),policy=np.array(args.policy),seed=np.array(task.seed))
                    print(json.dumps({'variant':name,'seed':task.seed,'condition':condition,'success':result['success']}),flush=True)
        audit_control_rows(completed,a,variant); verify_amendment(amendment_path,root=root)
        if sha256(amendment_path)!=config['amendment_sha256']: raise ValueError('amendment changed during control')
        config['complete']=True; (out/'config.json').write_text(json.dumps(config,indent=2,allow_nan=False)+'\n'); del wm
    summarize_control(amendment_path,root=root)


def summarize_control(amendment_path, *, root=ROOT):
    """Audit this amended contract, then reuse only pure statistic/render functions."""
    import csv
    from scripts.summarize_v2 import summarize, render_report
    a,frozen,manifest,directory=verify_amendment(amendment_path,root=root)
    parent=Path(amendment_path).parent; runs={}; receipt={}
    for name,variant in frozen['variants'].items():
        out=parent/'control'/name; config=json.loads((out/'config.json').read_text())
        rows=[json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
        if (config.get('complete') is not True or config.get('amendment_sha256')!=sha256(amendment_path)
                or config.get('runner_sha256')!=a['runner_sha256'] or config.get('adapter_sha256')!=variant['adapter_sha256']
                or config.get('freeze_sha256')!=ORIGINAL_FREEZE_SHA256
                or config.get('task_manifest_sha256')!=a['original_generation_manifest_sha256']):
            raise ValueError('amended control result identity changed or incomplete')
        expected_sources={k:v for k,v in frozen['source_hashes'].items() if k.endswith('.py') and Path(k).parts[0] in {'scripts','wm_recovery','integrations'}}
        if (config.get('source_hashes')!=expected_sources or config.get('adaptation')!=variant['adaptation']
                or config.get('assigned_seeds')!=FINAL_SEEDS_V2 or config.get('eligible_seeds')!=a['eligible_seeds']
                or config.get('generation_failed')!=[20021] or config.get('split')!=SPLIT
                or config.get('original_split')!='final_v2' or config.get('capture_view')!='policy_rgb'
                or config.get('episodes_expected')!=len(a['eligible_seeds'])*len(variant['evaluation']['conditions'])
                or config['args'].get('experiment_variant')!=name or config['args'].get('policy')!=variant['policy']
                or config['args'].get('model_seed')!=variant['model_seed']):
            raise ValueError('recorded control provenance differs from amendment')
        if any(config['args'].get(k)!=v for k,v in variant['evaluation'].items()): raise ValueError('control settings changed')
        if variant['adaptation']:
            validate_adapter_inference(variant['adaptation'],config.get('adapter_merged_for_inference'),config.get('merged_lora_layers'))
        check_runtime(config['base'],frozen); audit_control_rows(rows,a,variant)
        runs[name]=(config,{(r['condition'],r['seed']):r for r in rows})
        receipt[name]={'config_sha256':sha256(out/'config.json'),'episodes_sha256':sha256(out/'episodes.jsonl')}
    reference=next(iter(frozen['variants'])); summary=summarize(runs,reference)
    summary.update(assigned_count=30,evaluated_count=29,generation_failed=[20021],estimand=a['estimand'],
                   amendment_sha256=sha256(amendment_path),original_freeze_sha256=ORIGINAL_FREEZE_SHA256)
    target=parent/'summary'; target.mkdir(exist_ok=False)
    (target/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    page=render_report(summary,target)
    note='<div class="note"><b>评估前协议修订：30 个原始分配中，29 个任务成功生成，seed 20021 在原搜索预算内无法生成。</b><p>所有方法评估同一组 29 个任务，成功率分母为 29。未生成任务属于任务构造缺失，不计为模型失败；没有替换种子。本页不宣称完成原始 30 任务协议。</p></div>'
    (target/'report.html').write_text(page.replace('<div class="grid">',note+'<div class="grid">',1))
    (target/'run-receipts.json').write_text(json.dumps(receipt,indent=2)+'\n')
    with (target/'episodes.csv').open('x') as stream:
        fields=['variant','condition','seed','success','steps','final_position_error','final_angle_error','planning_time_s']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,(_,rows) in runs.items():
            for key in sorted(rows):writer.writerow({k:name if k=='variant' else rows[key][k] for k in fields})
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','forecasts','control','summary'],required=True)
    parser.add_argument('--amendment',type=Path,default=Path(__file__).with_name('amendment.json'))
    parser.add_argument('--freeze',type=Path,default=ROOT/'results/v2/experiment-freeze.json')
    parser.add_argument('--tasks',type=Path,default=ROOT/'results/v2/tasks-final')
    parser.add_argument('--device',default='mps')
    args=parser.parse_args()
    if args.stage=='prepare':
        create_amendment(args.freeze,args.tasks,args.amendment)
        print(json.dumps({'amendment':str(args.amendment),'sha256':sha256(args.amendment),'assigned':30,'eligible':29,'generation_failed':[20021]}))
    elif args.stage=='forecasts':run_forecasts(args.amendment,device=args.device)
    elif args.stage=='control':run_control(args.amendment,device=args.device)
    else:summarize_control(args.amendment)

if __name__=='__main__':main()
