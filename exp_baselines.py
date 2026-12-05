from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
S=42
def models():
    return {
     'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
     'k-NN (k=5)':make_pipeline(StandardScaler(),KNeighborsClassifier(5)),
     'Gaussian NB':GaussianNB(),
     'SVM (RBF)':make_pipeline(StandardScaler(),SVC(random_state=S)),
     'Decision Tree':DecisionTreeClassifier(random_state=S),
     'Random Forest (100)':RandomForestClassifier(100,random_state=S),
     'Extra Trees (100)':ExtraTreesClassifier(100,random_state=S),
     'Gradient Boosting':GradientBoostingClassifier(n_estimators=30,random_state=S),
     'MLP (64-32)':make_pipeline(StandardScaler(),MLPClassifier((64,32),max_iter=600,random_state=S)),
    }
def run(X,y,tag,groups=None):
    out={}
    skf=StratifiedKFold(10,shuffle=True,random_state=S)
    for name in models():
        accs=[];P=[];R=[];F=[];tr=[];lat=[]
        for tri,tei in skf.split(X,y):
            m=models()[name]; t=time.time(); m.fit(X[tri],y[tri]); tr.append(time.time()-t)
            p=m.predict(X[tei]); accs.append(accuracy_score(y[tei],p))
            a,b,c,_=precision_recall_fscore_support(y[tei],p,average='macro',zero_division=0)
            P.append(a);R.append(b);F.append(c)
            xs=X[tei][:100]; t=time.time()
            for r in xs: m.predict(r.reshape(1,-1))
            lat.append((time.time()-t)/len(xs)*1e6)
        sz=len(pickle.dumps(m))
        out[name]=dict(acc=accs,P=P,R=R,F1=F,train_s=float(np.mean(tr)),lat_us=float(np.mean(lat)),size_kb=sz/1024)
        print(tag,name,round(np.mean(accs),4),round(np.std(accs),4),flush=True)
    json.dump(out,open(f'results/baseline_{tag}.json','w'))
X,y,_=load1(); run(X,y,'D1')
d,X2,y2,_=load2(); keep=[i for i,c in enumerate(X2.columns) if not c.startswith('District_Name_')]; run(X2.values[:,keep],y2,'D2')
