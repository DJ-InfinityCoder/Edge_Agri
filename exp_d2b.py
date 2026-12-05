from common import *; from edgelib import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings; warnings.filterwarnings('ignore')
S=42; R={}
class W:
    def __init__(s,dt): s.estimators_=[dt]; s.classes_=dt.classes_; s.dt=dt
    def predict(s,X): return s.dt.predict(X)
def make(kind,T,dep,msl,cw,seed=S):
    if kind=='DT': return DecisionTreeClassifier(max_depth=dep,min_samples_leaf=msl,class_weight=cw,random_state=seed)
    return RandomForestClassifier(T,max_depth=dep,min_samples_leaf=msl,max_features=None,class_weight=cw,random_state=seed)
def fitq(m,Xa,ya):
    m.fit(Xa,ya); return (W(m) if isinstance(m,DecisionTreeClassifier) else m)
d,Xfull,y,fcls=load2(); colsF=list(Xfull.columns)
keep=[i for i,c in enumerate(colsF) if not c.startswith('District_Name_')]
X=Xfull.values[:,keep]; R['features']=[colsF[i] for i in keep]; R['fcls']=fcls
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=S)
skf=StratifiedKFold(5,shuffle=True,random_state=S)
cfgs=[('DT',1,dep,msl,cw) for dep in [8,10,12,16,20,None] for msl in [1,2,3,5] for cw in [None,'balanced']]
cfgs+=[('RF',T,dep,msl,None) for T in [3,5,10,20] for dep in [16,None] for msl in [1,2]]
grid=[]
for kind,T,dep,msl,cw in cfgs:
    m=make(kind,T,dep,msl,cw); cv=cross_validate(m,Xtr,ytr,cv=skf,scoring=['accuracy','f1_macro'])
    q=QForest(fitq(make(kind,T,dep,msl,cw),Xtr,ytr),Xtr) if False else None
    mm=make(kind,T,dep,msl,cw); w=fitq(mm,Xtr,ytr); q=QForest(w,Xtr)
    grid.append(dict(kind=kind,T=T,d=-1 if dep is None else dep,msl=msl,cw=str(cw),cv=float(cv['test_accuracy'].mean()),cv_f1=float(cv['test_f1_macro'].mean()),
       test=float(accuracy_score(yte,mm.predict(Xte))),qtest=float(accuracy_score(yte,q.predict(Xte))),nodes=q.nodes,bytes=q.bytes,visits=int(T*q.max_depth)))
    print(grid[-1],flush=True)
R['grid']=grid
inb=[g for g in grid if g['bytes']<=256*1024]; best=max(g['cv_f1'] for g in inb)
sel=min([g for g in inb if g['cv_f1']>=best-0.005],key=lambda g:g['bytes']); R['sel']=sel; R['best_cvf1']=best; print('SEL',sel,flush=True)
def cfg_of(g): return (g['kind'],g['T'],None if g['d']==-1 else g['d'],g['msl'],None if g['cw']=='None' else 'balanced')
def bench(g,name):
    mm=make(*cfg_of(g)); w=fitq(mm,Xtr,ytr); q=QForest(w,Xtr); p,ns,text,_=c_benchmark(q,Xte,f'/tmp/cb_{name}',opt='-Os')
    return mm,q,p,dict(ns=ns,text=text,bytes=q.bytes,nodes=q.nodes,agree=float((p==q.predict(Xte)).mean()),acc_c=float(accuracy_score(yte,p)),
        acc_float=float(accuracy_score(yte,mm.predict(Xte))),macro_f1_c=float(f1_score(yte,p,average='macro')),visits=int(g['T']*q.max_depth))
mm,q,p,R['cbench']=bench(sel,'sel')
# references: unpruned single tree, 100-tree RF default (as in baselines)
unp=dict(kind='DT',T=1,d=-1,msl=1,cw='None'); _,_,_,R['cbench_dt_unpruned']=bench(unp,'dtu')
rfd=RandomForestClassifier(100,random_state=S).fit(Xtr,ytr); qf=QForest(rfd,Xtr); pf_,nsf,tf,_=c_benchmark(qf,Xte,'/tmp/cb_rf100',opt='-Os')
R['cbench_rf100']=dict(ns=nsf,text=tf,bytes=qf.bytes,acc_c=float(accuracy_score(yte,pf_)),macro_f1_c=float(f1_score(yte,pf_,average='macro')),acc_float=float(accuracy_score(yte,rfd.predict(Xte))))
print(R['cbench'],R['cbench_dt_unpruned'],R['cbench_rf100'],flush=True)
pf=f1_score(yte,p,average=None,labels=range(len(fcls)),zero_division=0)
R['perclass']={fcls[i]:dict(f1=float(pf[i]),n=int((y==i).sum())) for i in range(len(fcls))}
np.save('results/d2_conf.npy',confusion_matrix(yte,p,labels=range(len(fcls))))
Xa=Xfull.values; ab={}
grp={'numeric only':[i for i,c in enumerate(colsF) if c in NUM2]}
grp['+crop']=grp['numeric only']+[i for i,c in enumerate(colsF) if c.startswith('Crop_')]
grp['+crop+soil']=grp['+crop']+[i for i,c in enumerate(colsF) if c.startswith('Soil_color_')]
grp['+crop+soil+district']=list(range(len(colsF)))
grp['no crop (num+soil)']=[i for i,c in enumerate(colsF) if c in NUM2 or c.startswith('Soil_color_')]
for k,c in grp.items():
    sc=cross_validate(DecisionTreeClassifier(random_state=S),Xa[:,c],y,cv=skf,scoring=['accuracy','f1_macro']); ab[k]=[float(sc['test_accuracy'].mean()),float(sc['test_accuracy'].std()),float(sc['test_f1_macro'].mean())]; print('abl',k,ab[k],flush=True)
R['ablation']=ab
dist=d.District_Name.values; lodo={}
for dn in sorted(set(dist)):
    te=dist==dn; m=make(*cfg_of(sel)).fit(X[~te],y[~te]); pr=m.predict(X[te])
    lodo[dn]=dict(acc=float(accuracy_score(y[te],pr)),f1=float(f1_score(y[te],pr,average='macro')),n=int(te.sum())); print('lodo',dn,lodo[dn],flush=True)
R['lodo']=lodo; R['majority']=float(np.bincount(y).max()/len(y))
fs={}; rg=np.random.default_rng(S)
for dn in sorted(set(dist)):
    te=np.where(dist==dn)[0]; rg.shuffle(te); h=len(te)//2; add,ev=te[:h],te[h:]
    trn=np.concatenate([np.where(dist!=dn)[0],add]); m=make(*cfg_of(sel)).fit(X[trn],y[trn]); pr=m.predict(X[ev])
    fs[dn]=dict(acc=float(accuracy_score(y[ev],pr)),f1=float(f1_score(y[ev],pr,average='macro'))); print('few',dn,fs[dn],flush=True)
R['fewshot']=fs
json.dump(R,open('results/edge_D2.json','w'),indent=1); print('DONE')
