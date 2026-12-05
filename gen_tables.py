import json,numpy as np
A=json.load(open('results/edge_D1.json')); B=json.load(open('results/edge_D2.json'))
b1=json.load(open('results/baseline_D1.json')); b2=json.load(open('results/baseline_D2.json'))
m=lambda v:np.mean(v)*100
o={}
# baselines
rows=[]
best1=max(m(v['acc']) for v in b1.values()); best2=max(m(v['acc']) for v in b2.values())
for n in b1:
    a1,a2=b1[n],b2[n]
    f=lambda x,b: (r'\textbf{%.2f}'%x if abs(x-b)<1e-9 else '%.2f'%x)
    rows.append(f"{n} & {f(m(a1['acc']),best1)}$\\pm${np.std(a1['acc'])*100:.2f} & {m(a1['F1']):.2f} & {f(m(a2['acc']),best2)}$\\pm${np.std(a2['acc'])*100:.2f} & {m(a2['F1']):.2f} \\\\")
o['baselines']='\n'.join(rows)
# edge footprint
def r(name,model,acc,f1,by,ns,vis): return f"{name} & {model} & {by:,} & {vis} & {ns:.0f} & {acc:.1f} & {f1} \\\\"
rows=[]
cb={(c['name'],c['opt']):c for c in A['cbench']}
for nm,lab in [('tiny','RF, $T{=}5$, $d{\\le}6$'),('selected','\\textbf{RF, $T{=}10$, $d{\\le}10$ (selected)}'),('mid','RF, $T{=}20$, $d{\\le}8$'),('full100','RF, $T{=}100$, full depth')]:
    c=cb[(nm,'-Os')]; rows.append(r('D1',lab,c['acc_c']*100,'--',c['text'],c['ns'],c['visits']))
c=B['cbench']; rows.append(r('D2','\\textbf{Single tree, $d{\\le}20$ (selected)}',c['acc_c']*100,f"{c['macro_f1_c']:.3f}",c['text'],c['ns'],c['visits']))
c=B['cbench_dt_unpruned']; rows.append(r('D2','Single tree, unpruned',c['acc_c']*100,f"{c['macro_f1_c']:.3f}",c['text'],c['ns'],c['visits']))
c=B['cbench_rf100']; rows.append(r('D2','RF, $T{=}100$, default',c['acc_c']*100,f"{c['macro_f1_c']:.3f}",c['text'],c['ns'],'3,200'))
o['edge']='\n'.join(rows)
# missing
names=['N','P','K','Temp','Hum','pH','Rain']; rows=[]
for n in ['Edge forest (clean)','Edge forest (noise-aug)','Edge forest (noise+mask-aug)','Random Forest (300)','SVM (RBF)','k-NN']:
    v=A['miss'][n]; rows.append(n.replace('Edge forest','Edge forest')+' & '+' & '.join('%.1f'%(a*100) for a in v['single'])+' & %.1f \\\\'%(v['double']*100))
o['miss']='\n'.join(rows)
# lodo
rows=[]
for dn in sorted(B['lodo']):
    l=B['lodo'][dn]; f=B['fewshot'][dn]; rows.append(f"{dn} & {l['n']} & {l['acc']*100:.1f} & {l['f1']*100:.1f} & {f['acc']*100:.1f} & {f['f1']*100:.1f} \\\\")
l=B['lodo']; f=B['fewshot']
rows.append(f"\\midrule Mean & -- & {np.mean([x['acc'] for x in l.values()])*100:.1f} & {np.mean([x['f1'] for x in l.values()])*100:.1f} & {np.mean([x['acc'] for x in f.values()])*100:.1f} & {np.mean([x['f1'] for x in f.values()])*100:.1f} \\\\")
o['lodo']='\n'.join(rows)
# ablation
rows=[]
for k,v in B['ablation'].items(): rows.append(f"{k} & {v[0]*100:.1f}$\\pm${v[1]*100:.1f} & {v[2]*100:.1f} \\\\")
o['abl']='\n'.join(rows)
# fed
rows=[]
for a in ['100','1.0','0.5','0.1']:
    v=A['fed'][a]; rows.append(f"{a} & {v['local'][0]*100:.1f} & {v['fed'][0]*100:.1f}$\\pm${v['fed'][1]*100:.1f} & {v['upload_bytes']:.0f} \\\\")
o['fed']='\n'.join(rows)
for k,v in o.items(): open(f'out/tab_{k}.tex','w').write(v+'\n')
print(o['edge']); print(o['lodo']); print(o['abl']); print(o['miss'])
