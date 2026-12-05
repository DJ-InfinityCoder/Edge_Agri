import numpy as np, subprocess, os, textwrap
NODE_BYTES=6
class QForest:
    """Quantised (uint16 thresholds) compact representation of a scikit-learn forest."""
    def __init__(self, rf, Xtr):
        self.lo=Xtr.min(0); self.hi=Xtr.max(0); self.span=np.where(self.hi>self.lo,self.hi-self.lo,1.0)
        self.T=len(rf.estimators_); self.nc=len(rf.classes_); self.classes=rf.classes_
        self.trees=[]
        for e in rf.estimators_:
            t=e.tree_; n=t.node_count
            L=t.children_left; R=t.children_right
            for i in range(n):
                if L[i]!=-1: assert L[i]==i+1   # DFS pre-order layout => implicit left child
            feat=np.where(L==-1,-1,t.feature).astype(np.int16)
            thr=np.zeros(n,dtype=np.int64)
            for i in range(n):
                if L[i]==-1:
                    thr[i]=int(rf.classes_[np.argmax(t.value[i,0])]) if False else int(np.argmax(t.value[i,0]))
                else:
                    f=t.feature[i]; q=np.floor((t.threshold[i]-self.lo[f])/self.span[f]*65535)
                    thr[i]=int(np.clip(q,0,65535))
            self.trees.append((feat,thr,np.where(R==-1,0,R).astype(np.int64)))
        self.nodes=sum(len(t[0]) for t in self.trees)
        self.max_depth=max(e.get_depth() for e in rf.estimators_)
    @property
    def bytes(self): return self.nodes*NODE_BYTES+(2 if self.nodes<=65535 else 4)*(self.T+1)
    def quant(self,X):
        return np.clip(np.round((X-self.lo)/self.span*65535),0,65535).astype(np.int64)
    def votes(self,X):
        Q=self.quant(X); n=len(Q); V=np.zeros((n,self.nc),dtype=np.int64); ar=np.arange(n)
        for feat,thr,right in self.trees:
            idx=np.zeros(n,dtype=np.int64)
            while True:
                f=feat[idx]; inner=f>=0
                if not inner.any(): break
                go_left=Q[ar,np.where(inner,f,0)]<=thr[idx]
                idx=np.where(inner,np.where(go_left,idx+1,right[idx]),idx)
            V[ar,thr[idx]]+=1
        return V
    def predict(self,X):
        V=self.votes(X); return V.argmax(1)
    def conf(self,X):
        V=self.votes(X); return V.max(1)/self.T
    def to_c(self,name='forest'):
        offs=[];nodes=[];o=0
        for feat,thr,right in self.trees:
            offs.append(o); o+=len(feat)
            for i in range(len(feat)): nodes.append((int(thr[i]),int(right[i]),int(feat[i])))
        offs.append(o)
        nf=len(self.lo); IDX='uint16_t' if self.nodes<=65535 else 'uint32_t'
        s=['#include <stdint.h>','#include <math.h>',f'typedef {IDX} IDXT;',f'#define NF {nf}',f'#define NT {self.T}',f'#define NC {self.nc}',
           'typedef struct { uint16_t thr; uint16_t right; int8_t feat; int8_t pad; } node_t;',
           'static const float LO[NF]={'+','.join(f'{v:.8e}f' for v in self.lo)+'};',
           'static const float INV[NF]={'+','.join(f'{65535.0/v:.8e}f' for v in self.span)+'};',
           f'static const {IDX} ROOT[NT+1]={{'+','.join(map(str,offs))+'};',
           'static const node_t NODES[]={'+','.join('{%d,%d,%d,0}'%n for n in nodes)+'};',
           textwrap.dedent('''
           int forest_predict(const float *x, float *conf){
             uint16_t q[NF]; uint8_t votes[NC]={0};
             for(int j=0;j<NF;j++){ float v=(x[j]-LO[j])*INV[j]; v=v<0?0:(v>65535?65535:v); q[j]=(uint16_t)(v+0.5f); }
             for(int t=0;t<NT;t++){
               IDXT b=ROOT[t], i=b;
               while(NODES[i].feat>=0){ i = (q[NODES[i].feat]<=NODES[i].thr) ? (IDXT)(i+1) : (IDXT)(b+NODES[i].right); }
               votes[NODES[i].thr]++;
             }
             int best=0; for(int c=1;c<NC;c++) if(votes[c]>votes[best]) best=c;
             if(conf) *conf=(float)votes[best]/NT;
             return best;
           }'''),]
        return '\n'.join(s)
def c_benchmark(qf,Xtest,workdir,opt='-Os',reps=200):
    os.makedirs(workdir,exist_ok=True)
    open(f'{workdir}/forest.c','w').write(qf.to_c())
    n,nf=Xtest.shape
    open(f'{workdir}/data.h','w').write(f'#define NS {n}\nstatic const float XS[NS][{nf}]={{'+','.join('{'+','.join(f'{v:.8e}f' for v in r)+'}' for r in Xtest)+'};')
    open(f'{workdir}/main.c','w').write(textwrap.dedent(f'''
      #include <stdio.h>
      #include <time.h>
      #include "data.h"
      int forest_predict(const float*,float*);
      int main(){{ volatile long sink=0; struct timespec a,b; float c;
        for(int i=0;i<NS;i++) printf("%d\\n",forest_predict(XS[i],&c));
        clock_gettime(CLOCK_MONOTONIC,&a);
        for(int r=0;r<{reps};r++) for(int i=0;i<NS;i++) sink+=forest_predict(XS[i],&c);
        clock_gettime(CLOCK_MONOTONIC,&b);
        double ns=((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/({reps}.0*NS);
        fprintf(stderr,"%f\\n",ns); return 0; }}'''))
    subprocess.run(f'cd {workdir} && gcc {opt} -c forest.c -o forest.o && gcc {opt} main.c forest.o -o bench -lm',shell=True,check=True)
    r=subprocess.run(f'cd {workdir} && ./bench',shell=True,capture_output=True,text=True)
    preds=np.array([int(v) for v in r.stdout.split()]); ns=float(r.stderr.strip())
    sz=subprocess.run(f'cd {workdir} && size forest.o',shell=True,capture_output=True,text=True).stdout.split('\n')[1].split()
    return preds,ns,int(sz[0]),int(sz[1])  # text, data (rodata counted in text)
