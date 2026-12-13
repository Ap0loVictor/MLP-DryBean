from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score
X,y=load(); X=X.values; EP=60; out={}
for K in (10,5):
    skf=StratifiedKFold(K,shuffle=True,random_state=42); folds=[]; cm=np.zeros((7,7),int)
    for i,(tr,te) in enumerate(skf.split(X,y)):
        Xtr,Xte=zscore(X[tr],X[te]); Ytr,Yte=onehot(y[tr]),onehot(y[te])
        m=MLP([16,90,7],'relu',seed=i+1)
        H=m.fit(Xtr,Ytr,epochs=EP,lr=0.01,mom=0.9,batch=64,evalsets={'test':(Xte,Yte)})
        p=m.predict(Xte); H['prf']=prf(y[te],p); H['f1_cls']=f1_score(y[te],p,average=None); H['cm']=confusion_matrix(y[te],p,labels=range(7)); cm+=H['cm']
        H['final']=dict(train_loss=H['train_loss'][-1],train_acc=H['train_acc'][-1],loss=H['test_loss'][-1],acc=H['test_acc'][-1]); folds.append(H)
        print(K,i+1,round(H['final']['loss'],4),round(H['final']['acc'],4),round(H['prf']['f1'],4),flush=True)
    out[K]=dict(folds=folds,cm=cm)
save('q7',out)
