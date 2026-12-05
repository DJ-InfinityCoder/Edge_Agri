from common import *; from edgelib import *
import itertools
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
S=42; R={}
X,y,cls=load1()
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=S)
skf=StratifiedKFold(5,shuffle=True,random_state=S)
# ---- 1. compact-forest grid (selection on train-CV only) ----
grid=[]
for T in [1,3,5,10,20,50,100]:
    for d in [3,4,5,6,8,10,None]:
        rf=RandomForestClassifier(T,max_depth=d,random_state=S)
        cv=cross_val_score(rf,Xtr,ytr,cv=skf).mean()
        rf.fit(Xtr,ytr); q=QForest(rf,Xtr)
        grid.append(dict(T=T,d=-1 if d is None else d,cv=float(cv),test=float(accuracy_score(yte,rf.predict(Xte))),
                         qtest=float(accuracy_score(yte,q.predict(Xte))),nodes=q.nodes,bytes=q.bytes,visits=int(T*q.max_depth)))
        print('grid',grid[-1],flush=True)
R['grid']=grid
full=max(g['cv'] for g in grid if g['T']==100 and g['d']==-1)
inb=[g for g in grid if g['bytes']<=256*1024]; bestcv=max(g['cv'] for g in inb)
cand=[g for g in inb if g['cv']>=bestcv-0.005]
sel=min(cand,key=lambda g:g['bytes']); R['sel']=sel; R['full_cv']=full; print('SELECTED',sel)
T0,D0=sel['T'],sel['d']
# ---- 2. C export benchmark for selected + reference configs ----
cb=[]
for name,(T,d) in {'selected':(T0,D0),'tiny':(5,6),'mid':(20,8),'full100':(100,-1)}.items():
    rf=RandomForestClassifier(T,max_depth=None if d==-1 else d,random_state=S).fit(Xtr,ytr); q=QForest(rf,Xtr)
    for opt in ['-O2','-Os']:
        p,ns,text,_=c_benchmark(q,Xte,f'/tmp/cb_{name}',opt=opt)
        cb.append(dict(name=name,T=T,d=d,opt=opt,ns=ns,text=text,model_bytes=q.bytes,agree=float((p==q.predict(Xte)).mean()),
                       acc_c=float(accuracy_score(yte,p)),acc_float=float(accuracy_score(yte,rf.predict(Xte))),visits=int(T*q.max_depth)))
        print('C',cb[-1],flush=True)
R['cbench']=cb
# ---- 3. edge-cloud gating ----
edge=RandomForestClassifier(T0,max_depth=None if D0==-1 else D0,random_state=S).fit(Xtr,ytr); qe=QForest(edge,Xtr)
cloud=RandomForestClassifier(300,random_state=S).fit(Xtr,ytr)
pe=qe.predict(Xte); ce=qe.conf(Xte); pc=cloud.predict(Xte)
gate=[]
for tau in np.round(np.arange(0.0,1.0001,0.05),2):
    off=ce<tau; p=np.where(off,pc,pe)
    gate.append(dict(tau=float(tau),off=float(off.mean()),acc=float(accuracy_score(yte,p))))
R['gate']=gate; R['edge_acc']=float(accuracy_score(yte,pe)); R['cloud_acc']=float(accuracy_score(yte,pc))
# ECE of vote fraction
bins=np.linspace(0,1,11); ece=0
for a,b in zip(bins[:-1],bins[1:]):
    m=(ce>a)&(ce<=b)
    if m.any(): ece+=m.mean()*abs((pe[m]==yte[m]).mean()-ce[m].mean())
R['ece']=float(ece)
R['conf_correct']=float(ce[pe==yte].mean()); R['conf_wrong']=float(ce[pe!=yte].mean()) if (pe!=yte).any() else None
print('gate',R['edge_acc'],R['cloud_acc'],R['ece'],flush=True)
# ---- 4. robustness: noise & missing sensors ----
sd=Xtr.std(0); lo=np.array([0,0,0,-10,0,0,0.]); hi=np.array([200,200,300,60,100,14,400.])
def noisy(Xa,k,rng): return np.clip(Xa+rng.normal(0,1,Xa.shape)*sd*k,lo,hi)
rng=np.random.default_rng(S)
def aug(Xa,ya,reps=3,kmax=0.3,pmask=0.0):
    Xs=[Xa];ys=[ya];med=np.median(Xa,0)
    for _ in range(reps):
        k=rng.uniform(0,kmax,(len(Xa),1)); Z=np.clip(Xa+rng.normal(0,1,Xa.shape)*sd*k,lo,hi)
        if pmask>0: M=rng.random(Z.shape)<pmask; Z=np.where(M,med,Z)
        Xs.append(Z);ys.append(ya)
    return np.vstack(Xs),np.concatenate(ys)
Xa,ya=aug(Xtr,ytr,3,0.3,0.0); Xm,ym=aug(Xtr,ytr,3,0.3,0.15)
mk=lambda Xf,yf: QForest(RandomForestClassifier(T0,max_depth=None if D0==-1 else D0,random_state=S).fit(Xf,yf),Xf)
models={'Edge forest (clean)':qe,'Edge forest (noise-aug)':mk(Xa,ya),'Edge forest (noise+mask-aug)':mk(Xm,ym),
        'Random Forest (300)':cloud,'SVM (RBF)':make_pipeline(StandardScaler(),SVC(random_state=S)).fit(Xtr,ytr),
        'k-NN':make_pipeline(StandardScaler(),KNeighborsClassifier(5)).fit(Xtr,ytr)}
ks=[0,0.05,0.1,0.2,0.3,0.5]; noise={}
for n,m in models.items():
    r=[]
    for k in ks:
        accs=[accuracy_score(yte,m.predict(noisy(Xte,k,rng))) for _ in range(20)]
        r.append((float(np.mean(accs)),float(np.std(accs))))
    noise[n]=r
R['noise']=noise; R['ks']=ks; print('noise done',flush=True)
med=np.median(Xtr,0); miss={}
for n,m in models.items():
    r=[]
    for j in range(7):
        Z=Xte.copy(); Z[:,j]=med[j]; r.append(float(accuracy_score(yte,m.predict(Z))))
    # random 2-sensor failure
    a2=[]
    for _ in range(30):
        js=rng.choice(7,2,replace=False); Z=Xte.copy(); Z[:,js]=med[js]; a2.append(accuracy_score(yte,m.predict(Z)))
    miss[n]=dict(single=r,double=float(np.mean(a2)))
R['miss']=miss; print('miss done',flush=True)
# ---- 5. sensor subset search ----
sub={}
for r_ in range(1,8):
    best=None
    for c in itertools.combinations(range(7),r_):
        rf=RandomForestClassifier(T0,max_depth=None if D0==-1 else D0,random_state=S)
        a=cross_val_score(rf,Xtr[:,c],ytr,cv=skf).mean()
        if best is None or a>best[0]: best=(float(a),c)
    sub[r_]=dict(cv=best[0],feats=[F1[i] for i in best[1]])
    print('subset',r_,sub[r_],flush=True)
R['subsets']=sub
# named sets
named={}
for nme,c in {'soil (N,P,K,pH)':[0,1,2,5],'climate (T,H,R)':[3,4,6],'all':list(range(7))}.items():
    rf=RandomForestClassifier(T0,max_depth=None if D0==-1 else D0,random_state=S)
    named[nme]=float(cross_val_score(rf,Xtr[:,c],ytr,cv=skf).mean())
R['named']=named
loo={}
for j in range(7):
    c=[i for i in range(7) if i!=j]
    rf=RandomForestClassifier(T0,max_depth=None if D0==-1 else D0,random_state=S)
    loo[F1[j]]=float(cross_val_score(rf,Xtr[:,c],ytr,cv=skf).mean())
R['loo']=loo
imp=RandomForestClassifier(100,random_state=S).fit(Xtr,ytr).feature_importances_; R['imp']=dict(zip(F1,map(float,imp)))
# ---- 6. federated tree-union ----
def dirichlet_parts(yv,K,alpha,rng):
    idx=[[] for _ in range(K)]
    for c in np.unique(yv):
        ii=np.where(yv==c)[0]; rng.shuffle(ii); p=rng.dirichlet([alpha]*K)
        cuts=(np.cumsum(p)*len(ii)).astype(int)[:-1]
        for k,part in enumerate(np.split(ii,cuts)): idx[k]+=part.tolist()
    return idx
K=10; fed={}
dd=None if D0==-1 else D0
cent=RandomForestClassifier(T0,max_depth=dd,random_state=S).fit(Xtr,ytr); cacc=accuracy_score(yte,cent.predict(Xte))
for alpha in [100,1.0,0.5,0.1]:
    L=[];Fd=[];up=[]
    for rep in range(10):
        rg=np.random.default_rng(100+rep); parts=dirichlet_parts(ytr,K,alpha,rg)
        per=max(1,T0//K); trees=[];la=[];ups=[]
        allc=np.arange(22)
        for k in range(K):
            ii=np.array(parts[k])
            if len(ii)<5: continue
            m=RandomForestClassifier(per,max_depth=dd,random_state=rep*K+k).fit(Xtr[ii],ytr[ii])
            # map local classes to global
            Vm=np.zeros((len(Xte),22)); pr=m.predict_proba(Xte); Vm[:,m.classes_]=pr
            la.append(accuracy_score(yte,Vm.argmax(1)))
            trees.append((m,ii)); ups.append(QForest(m,Xtr[ii]).bytes if False else sum(e.tree_.node_count for e in m.estimators_)*NODE_BYTES)
        # federated = vote over all clients' trees (hard vote, global class ids)
        V=np.zeros((len(Xte),22))
        for m,ii in trees:
            for e in m.estimators_:
                pe_=m.classes_[e.predict(Xte).astype(int)]; V[np.arange(len(Xte)),pe_]+=1
        L.append(float(np.mean(la))); Fd.append(float(accuracy_score(yte,V.argmax(1)))); up.append(float(np.mean(ups)))
    fed[str(alpha)]=dict(local=[float(np.mean(L)),float(np.std(L))],fed=[float(np.mean(Fd)),float(np.std(Fd))],upload_bytes=float(np.mean(up)))
    print('fed',alpha,fed[str(alpha)],flush=True)
R['fed']=fed; R['fed_central']=float(cacc)
json.dump(R,open('results/edge_D1.json','w'),indent=1); print('DONE')
