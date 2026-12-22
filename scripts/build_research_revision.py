"""Build manuscript evidence from saved results; never load a model or simulator.

Run with the bundled scientific Python runtime. Existing test locks, source
measurements, checkpoints, and research decisions are read-only inputs.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String, Line
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper/revised'
DATA = OUT / 'data/revision'
TABLES = OUT / 'tables'
FIGS = OUT / 'figures'
NAMES = {'vicreg_action': 'VICReg + action', 'mse_action': 'MSE + action',
         'rssm': 'RSSM stochastic mean', 'vicreg_noaction': 'No action'}
COLORS = {'vicreg_action': '#C65D3B', 'mse_action': '#147D92', 'rssm': '#6553A0'}


def read_json(p):
    return json.loads((ROOT / p).read_text())


def save_json(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def tex_num(v):
    return 'undef.' if v is None else f'{v:.3f}'


def inventory():
    entries = []
    extensions = {'.py', '.md', '.tex', '.bib', '.yaml', '.yml', '.json', '.jsonl', '.csv', '.sh', '.txt'}
    excluded = {'.git', '.build', '.pytest_cache', '__pycache__', 'node_modules'}
    for p in sorted(ROOT.rglob('*')):
        rel = p.relative_to(ROOT)
        if not p.is_file() or any(s in excluded for s in rel.parts) or rel.parts[0] == 'output':
            continue
        if rel.parts[:2] == ('paper', 'revised'):
            continue
        if p.suffix not in extensions:
            continue
        body = p.read_bytes()
        entry = {'path': str(rel), 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
        if p.suffix == '.py':
            try:
                tree = ast.parse(body)
                entry['definitions'] = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            except SyntaxError as exc:
                entry['parse_error'] = str(exc)
        entries.append(entry)
    save_json(DATA / 'repository_inventory.json', {
        'scope': 'All matching repository text files read and hashed; Python definitions indexed. This is an inventory, not a claim of manual line-by-line review.',
        'files': entries,
    })
    return len(entries)


def canonical():
    saved = read_json('experiments/runs/canonical_counterfactual/headline.json')
    paths = ['experiments/runs/mpm_high_multih/branch_rows_physindex_v2.csv',
             'experiments/runs/mpm_high_test_final/branch_rows_physindex_v2.csv']
    frames = []
    sources = []
    for name in paths:
        p = ROOT / name
        frame = pd.read_csv(p)
        if 'regime' not in frame:
            frame['regime'] = frame['fork_id'].str.split(':').str[0]
        frame.loc[frame.cosine_status != 'ok', 'cosine'] = np.nan
        frames.append(frame)
        sources.append({'path': name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'rows': len(frame)})
    raw = pd.concat(frames, ignore_index=True)
    keys = ['regime', 'model', 'seed', 'protocol', 'horizon']
    values = ['cosine', 'response_ratio', 'rms_pos', 'raster_mse']
    ep = raw.groupby(keys + ['episode'], dropna=False)[values].median().reset_index()
    seed = ep.groupby(keys, dropna=False)[values].median().reset_index()
    head = seed.groupby(['regime', 'model', 'protocol', 'horizon'])[values].median().reset_index()
    for row in saved['rows']:
        match = head
        for k in ['regime', 'model', 'protocol', 'horizon']:
            match = match[match[k] == row[k]]
        assert len(match) == 1
        for k in values:
            observed = float(match.iloc[0][k])
            expected = row[k]
            assert (np.isnan(observed) and expected is None) or np.isclose(observed, expected, rtol=1e-10, atol=1e-12), (row, k, observed)
    seed.to_csv(DATA / 'canonical_seed_summary.csv', index=False)
    ep.to_csv(DATA / 'canonical_episode_summary.csv', index=False)
    rows = saved['rows']
    high = [r for r in rows if r['regime'] == 'mpm_high_test' and r['protocol'] == 'open_loop']
    table = []
    for model in NAMES:
        one = next(r for r in high if r['model'] == model and r['horizon'] == 1)
        ten = next(r for r in high if r['model'] == model and r['horizon'] == 10)
        table.append(f"{NAMES[model]} & {tex_num(one['cosine'])} & {tex_num(one['response_ratio'])} & {tex_num(ten['cosine'])} & {tex_num(ten['response_ratio'])} " + r'\\')
    (TABLES / 'high_test_rows.tex').write_text('\n'.join(table)+'\n')
    per_seed=[]
    for model in NAMES:
        for s in range(42,47):
            ss=seed[(seed.regime=='mpm_high_test') & (seed.model==model) & (seed.seed==s) & (seed.protocol=='open_loop')]
            a=ss[ss.horizon==1].iloc[0]; b=ss[ss.horizon==10].iloc[0]
            fmt=lambda v:'undef.' if pd.isna(v) else f'{v:.3f}'
            per_seed.append(f"{NAMES[model]} & {s} & {fmt(a.cosine)} & {fmt(b.cosine)} & {fmt(a.response_ratio)} & {fmt(b.response_ratio)} " + r'\\')
    (TABLES/'high_test_per_seed.tex').write_text('\n'.join(per_seed)+'\n')
    return seed, high, sources


def plot_high(seed):
    drawing=Drawing(650,270)
    for panel,metric,title,ylim in [(0,'cosine','Direction: cosine',1.02),(1,'response_ratio','Magnitude: norm ratio',1.4)]:
        left=50+panel*325
        chart=LinePlot();chart.x=left;chart.y=65;chart.width=255;chart.height=163
        chart.xValueAxis.valueMin=1;chart.xValueAxis.valueMax=10
        chart.xValueAxis.valueSteps=[1,5,10]
        chart.yValueAxis.valueMin=0;chart.yValueAxis.valueMax=ylim
        chart.yValueAxis.valueSteps=[0,.5,1] if metric=='cosine' else [0,.5,1,1.4]
        for ax in [chart.xValueAxis,chart.yValueAxis]:
            ax.labels.fontName='Helvetica';ax.labels.fontSize=14
            ax.strokeColor=HexColor('#B8C1C5')
        chart.data=[];styles=[]
        for model in COLORS:
            sub=seed[(seed.regime=='mpm_high_test') & (seed.model==model) & (seed.protocol=='open_loop')]
            for s in range(42,47):
                pts=[(h,float(sub[(sub.seed==s)&(sub.horizon==h)].iloc[0][metric])) for h in [1,5,10]]
                chart.data.append(pts);styles.append((COLORS[model],.45))
            pts=[(h,float(sub[sub.horizon==h][metric].median())) for h in [1,5,10]]
            chart.data.append(pts);styles.append((COLORS[model],2.4))
        for i,(color,width) in enumerate(styles):
            chart.lines[i].strokeColor=HexColor(color);chart.lines[i].strokeWidth=width
        drawing.add(chart)
        drawing.add(String(left,245,title,fontName='Helvetica-Bold',fontSize=17,fillColor=HexColor('#142C3A')))
        drawing.add(String(left+105,33,'Horizon',fontName='Helvetica',fontSize=14))
    for i,(model,color) in enumerate(COLORS.items()):
        x=52+i*195;drawing.add(Line(x,6,x+18,6,strokeColor=HexColor(color),strokeWidth=2))
        drawing.add(String(x+23,3,NAMES[model],fontName='Helvetica',fontSize=14))
    renderPDF.drawToFile(drawing,str(FIGS/'high_test_direction.pdf'))


def planning():
    frame=pd.read_csv(ROOT/'experiments/runs/mpm_high_planning_matched/seed_summary.csv')
    summary=frame.groupby(['model','library','horizon'])[['latent_top1','mean_chosen_rms','mean_regret']].mean().reset_index()
    summary.to_csv(DATA/'planning_summary.csv',index=False)
    table=[]
    for model in ['mse_action','vicreg_action','rssm','vicreg_noaction']:
        vals=[]
        for lib in ['constant','sequence']:
            for h in [5,10]:
                r=summary[(summary.model==model)&(summary.library==lib)&(summary.horizon==h)].iloc[0]
                vals.append(f'{100*r.latent_top1:.1f}')
        table.append(NAMES[model]+' & '+' & '.join(vals)+r' \\')
    (TABLES/'matched_planning_rows.tex').write_text('\n'.join(table)+'\n')
    return summary


def arm():
    data=read_json('experiments/runs/arm_campaign_v2/test_once/summary.json')['summary']
    names={'vicreg':'VICReg + action','mse':'MSE + action','rssm':'RSSM stochastic mean','noaction':'No action'}
    table=[]
    for model,name in names.items():
        vals=[]
        for h in [1,5,10]:
            r=next(r for r in data if r['model']==model and r['checkpoint']=='best' and r['horizon']==h)
            ratio=float(np.median(r['seed_response_ratio']))
            vals.append(f"{tex_num(r['cosine_median_of_seeds'])} / {ratio:.2f}")
        table.append(name+' & '+' & '.join(vals)+r' \\')
    (TABLES/'arm_test_rows.tex').write_text('\n'.join(table)+'\n')
    (DATA/'arm_summary.json').write_text(json.dumps(data,indent=2)+'\n')
    return data


def goals():
    develop=read_json('experiments/runs/goal_equivalence_v1/develop_summary.json')
    replicate=read_json('experiments/runs/goal_equivalence_v1/replicate_summary.json')
    methods={'pixel_full':'Pixel MSE','mse_s42_visual':'MSE seed 42','mse_s43_visual':'MSE seed 43',
             'rssm_s42_visual':'RSSM seed 42','rssm_s43_visual':'RSSM seed 43',
             'vicreg_s42_visual':'VICReg seed 42','vicreg_s43_visual':'VICReg seed 43',
             'resnet18_visual':'Frozen ResNet-18','crop_object':'Object crop','physical_oracle':'Physical oracle'}
    table=[];rows=[]
    for method,name in methods.items():
        vals=[]
        for phase,data in [('development',develop),('replication',replicate)]:
            stats=data['tasks']['object_xy']['methods'][method]['paired_effect']
            vals.append(f"{100*stats['mean']:.1f} [{100*stats['ci_low']:.1f}, {100*stats['ci_high']:.1f}]")
            rows.append({'method':method,'name':name,'phase':phase,**stats})
        table.append(name+' & '+' & '.join(vals)+r' \\')
    (TABLES/'goal_equivalence_rows.tex').write_text('\n'.join(table)+'\n')
    save_json(DATA/'goal_equivalence_summary.json',rows)
    return rows


def main():
    for p in [DATA,TABLES,FIGS]:p.mkdir(parents=True,exist_ok=True)
    n=inventory()
    seed,high,sources=canonical();plot_high(seed)
    plan=planning();arm_data=arm();goal_data=goals()
    for name in ['experiments/runs/intervention_decomposition_holdout/summary.json',
                 'experiments/runs/goal_equivalence_v1/confirmation.json']:
        stem = Path(name).parent.name.replace('intervention_decomposition_holdout', 'decomposition_holdout')
        save_json(DATA / (stem + '.json'), read_json(name))
    save_json(DATA/'deck_evidence.json',{'high':high,'seed_rows':json.loads(seed.to_json(orient='records')),
        'planning':json.loads(plan.to_json(orient='records')),'arm':arm_data,'goals':goal_data})
    save_json(DATA/'build_receipt.json',{'indexed_text_files':n,'canonical_headlines_verified':True,
        'sources':sources,'models_loaded':False,'simulators_run':False,'test_episodes_rescored':False})
    print(f'Indexed {n} text files. Independently verified all saved canonical headlines against corrected branch rows. Tables and figure written.')


if __name__=='__main__':main()
