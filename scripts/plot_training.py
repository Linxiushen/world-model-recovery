"""Export actual training/validation curves as standalone scientific figures."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for directory in args.training:
        log=json.loads((directory/'training.json').read_text())
        controls=json.loads((directory/'validation_controls.json').read_text())
        records.append({'seed':log['metadata']['model_seed'],'log':log,'controls':controls,
            'adapter_sha256':hashlib.sha256((directory/'adapter.pt').read_bytes()).hexdigest()})
    colors=['#2864dc','#7b42bd','#d97722']
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for record,color in zip(records,colors):
        step=record['log']['metadata']['config']['steps_per_epoch']
        history=record['log']['epochs']
        axes[0].plot([r['epoch']*step for r in history],
                     [r['validation']['visual_mse'] for r in history],
                     marker='o',markersize=3,linewidth=1.8,color=color,label=f"Adaptation seed {record['seed']}")
    axes[0].set(xlabel='Optimizer updates (batch size 4)',ylabel='Held-out visual latent MSE',
                title='Small LoRA adaptation of released DINO-WM')
    axes[0].legend(frameon=False,fontsize=8);axes[0].grid(alpha=.2)
    controls=np.array([[r['controls'][k]['visual_mse'] for k in ('true','shuffled','no_action')] for r in records])
    axes[1].bar(['Matched action','Shuffled action','Physical zero'],controls.mean(0),
                yerr=controls.std(0,ddof=1),capsize=4,color=['#2864dc','#a4adbb','#cad0da'])
    axes[1].set(ylabel='Held-out visual latent MSE',title='Action controls: mean ± SD across adaptations',ylim=(0,.42))
    axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(args.out/'training-validation.png',dpi=180)
    fig.savefig(args.out/'training-validation.svg')
    plt.close(fig)
    rows=[]
    for r in records:
        initial=r['log']['epochs'][0]['validation']['visual_mse'];final=r['controls']['true']['visual_mse']
        rows.append({'adaptation_seed':r['seed'],'initial_visual_mse':initial,'selected_visual_mse':final,
                     'relative_reduction':1-final/initial,'selected_round':r['log']['metadata']['selected_epoch'],
                     'optimizer_updates':r['log']['epochs'][-1]['epoch']*r['log']['metadata']['config']['steps_per_epoch'],
                     'adapter_sha256':r['adapter_sha256'],'controls':r['controls']})
    (args.out/'metrics.json').write_text(json.dumps({'models':rows,
        'scope':'Validation prediction results; do not imply a closed-loop success improvement.',
        'round_definition':'Each recorded epoch is 50 sampled optimizer updates, not a complete dataset pass.'},indent=2)+'\n')


if __name__=='__main__':main()
