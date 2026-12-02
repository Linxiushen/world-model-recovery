"""Check predictor-only autocast against validation observations before freezing."""
import argparse
import json
from pathlib import Path
import torch
from integrations.dino_wm import DinoWM
from wm_recovery.adaptation import load_adapter, merge_lora_for_inference
from wm_recovery.precision import predictor_autocast
from wm_recovery.provenance import sha256
from scripts.cache_latents import require_same_model
from scripts.train_adapter import load_cache, evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='mps')
    args=p.parse_args()
    if args.out.exists():raise ValueError('output already exists')
    manifest,episodes,indices=load_cache(args.validation,'validation')
    wm=DinoWM(device=args.device)
    require_same_model(manifest['base'],wm.metadata)
    metadata=load_adapter(wm.model.predictor,args.adapter,wm.metadata['checkpoint_sha256'])
    if set(manifest['seeds'])!=set(metadata['validation_seeds']):raise ValueError('wrong validation partition')
    merge_lora_for_inference(wm.model.predictor)
    outcomes={}
    for precision in ('fp32','fp16'):
        with predictor_autocast(wm.device,precision):
            outcomes[precision]={mode:evaluate(wm,episodes,indices,8,mode) for mode in ('true','shuffled','no_action')}
    ratio=outcomes['fp16']['true']['visual_mse']/outcomes['fp32']['true']['visual_mse']
    output={'complete':True,'split':'validation','adapter_sha256':sha256(args.adapter),
            'cache_manifest_sha256':sha256(args.validation/'manifest.json'),'base':wm.metadata,'outcomes':outcomes,
            'fp16_over_fp32_true_mse_ratio':ratio,'prediction_quality_gate_passed':ratio<=1.02 and all(
                outcomes['fp16']['true']['visual_mse']<outcomes['fp16'][control]['visual_mse'] for control in ('shuffled','no_action')),
            'scope':'Numerical accuracy and action dependence on validation, not closed-loop control quality.'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output))


if __name__=='__main__':main()
