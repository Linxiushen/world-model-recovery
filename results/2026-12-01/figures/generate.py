"""Plot completed frozen results; figure assembly is not part of the controller."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MAIN = ROOT / 'results/2026-12-01/final/summary/summary.json'
ALARM = ROOT / 'results/2026-12-01/alarm-ablation/summary.json'
main = json.loads(MAIN.read_text())
alarm = json.loads(ALARM.read_text())
for s in (main, alarm):
    if not s['complete'] or s['diagnostics']:
        raise ValueError('Refuse to plot incomplete or invalid evidence')
conditions = [('clean','Clean'), ('block_shift','Block shift'), ('camera_shift','Camera shift')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'svg.fonttype':'none'})
colors = {'base':'#25354b','adapted':'#246fc0','residual':'#c57620'}
fig,axes = plt.subplots(1,3,figsize=(13,5.3),sharey=True)
for ax,(c,title) in zip(axes,conditions):
    items=[('Frozen',main['comparisons']['adapted_mpc']['replicates']['0']['conditions'][c]['paired_bootstrap']['baseline'],colors['base'])]
    for policy,key,label in [('adapted_mpc','adapted','LoRA'),('residual_mpc','residual','Reset')]:
        for seed in ('0','1','2'):
            items.append((f'{label} {seed}',main['comparisons'][policy]['replicates'][seed]['conditions'][c]['paired_bootstrap']['candidate'],colors[key]))
    for x,(label,r,color) in enumerate(items):
        y=100*r['rate']; lo,hi=[100*v for v in r['ci95']]
        ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',color=color,capsize=3,ms=6,lw=1.5)
        ax.annotate(f"{r['count']}/{r['total']}",(x,y),xytext=(0,12),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(range(len(items)),[i[0] for i in items],rotation=45,ha='right')
    ax.set_title(title,loc='left',fontweight='bold'); ax.grid(axis='y',alpha=.18); ax.set_ylim(-2,102)
axes[0].set_ylabel('First-hit success (%)')
fig.suptitle('Closed-loop control: every adaptation seed is shown',x=.06,ha='left',fontweight='bold',fontsize=16)
fig.text(.06,.025,'30 fixed tasks per condition. Error bars: Wilson 95%. Same pretrained checkpoint; one shared frozen baseline.\nGround-truth evaluator stops at first goal entry. This is not autonomous visual stopping or a holding metric.',fontsize=9,color='#465268')
fig.subplots_adjust(left=.06,right=.985,bottom=.25,top=.82,wspace=.10)
for ext in ('png','svg'): fig.savefig(OUT/f'control-success.{ext}',dpi=180,facecolor='white')
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(13,5.8),sharex=True,sharey=True)
for ax,(c,title) in zip(axes,conditions):
    labels=[]
    for offset,(summary,policy,key,label) in enumerate([(main,'adapted_mpc','adapted','LoRA − frozen'),(alarm,'residual_mpc','residual','Reset − LoRA')]):
        for j,seed in enumerate(('0','1','2')):
            y=5-(offset*3+j); r=summary['comparisons'][policy]['replicates'][seed]['conditions'][c]['paired_bootstrap']['difference']
            delta=100*r['delta'];lo,hi=[100*v for v in r['bootstrap_ci95']]
            ax.errorbar(delta,y,xerr=[[delta-lo],[hi-delta]],fmt='o',color=colors[key],capsize=3,lw=1.8)
            labels.append(f'{label}, seed {seed}')
    ax.axvline(0,color='#202938',lw=1,alpha=.6);ax.grid(axis='x',alpha=.18)
    ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('Success difference (percentage points)');ax.set_xlim(-45,45)
axes[0].set_yticks(range(5,-1,-1),labels)
fig.suptitle('Does adaptation help, and does the reset add value?',x=.04,ha='left',fontweight='bold',fontsize=16)
fig.text(.04,.035,'Paired bootstrap 95% intervals; 10,000 resamples of the 30 environment-seed pairs per condition and training seed.\nNominal, exploratory, not multiplicity-adjusted. Shared tasks/base model make cross-seed comparisons dependent.\nIntervals touching/crossing zero do not establish improvement; conservative bounds and Wilson intervals remain in the raw summaries.',fontsize=9,color='#465268')
fig.subplots_adjust(left=.19,right=.985,bottom=.22,top=.81,wspace=.1)
for ext in ('png','svg'):fig.savefig(OUT/f'paired-effects.{ext}',dpi=180,facecolor='white')
plt.close(fig)
manifest={'schema':'final_control_figures_v1','complete':True,'scope':'Presentation of frozen primary outcomes and matched-adapter reset ablation; no new control runs or parameter changes','inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (MAIN,ALARM)},'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.suffix in ('.png','.svg')}}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
