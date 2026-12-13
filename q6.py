from common import *
from sklearn.metrics import confusion_matrix
d=D(); q5=load_('q5'); top6=sorted(q5['order'][:6].tolist()); SEEDS=[1,2,3,4,5]; EP=60
CFGS={'A: 1×90 | 16 atrib. | lr 0,01 | m 0,9':dict(h=[90],f=list(range(16)),lr=0.01,mo=0.9),
      'B: 2×90 | 16 atrib. | lr 0,01 | m 0,9':dict(h=[90,90],f=list(range(16)),lr=0.01,mo=0.9),
      'C: 3×50 | 16 atrib. | lr 0,01 | m 0,9':dict(h=[50]*3,f=list(range(16)),lr=0.01,mo=0.9),
      'D: 1×80 | Top-6 atrib. | lr 0,05 | m 0,5':dict(h=[80],f=top6,lr=0.05,mo=0.5)}
res={}
for name,c in CFGS.items():
    res[name]=[]
    f=c['f']; Xtr,Xva,Xte=d['Xtr'][:,f],d['Xva'][:,f],d['Xte'][:,f]
    for s in SEEDS:
        m=MLP([len(f)]+c['h']+[7],'relu',seed=s)
        H=m.fit(Xtr,d['Ytr'],epochs=EP,lr=c['lr'],mom=c['mo'],batch=64,evalsets={'val':(Xva,d['Yva']),'test':(Xte,d['Yte'])})
        H['last']=dict(train=m.loss_acc(Xtr,d['Ytr']),test=m.loss_acc(Xte,d['Yte']),prf=prf(d['yte'],m.predict(Xte)),prf_tr=prf(d['ytr'],m.predict(Xtr)))
        m.restore_best()
        H['best']=dict(train=m.loss_acc(Xtr,d['Ytr']),test=m.loss_acc(Xte,d['Yte']),prf=prf(d['yte'],m.predict(Xte)),prf_tr=prf(d['ytr'],m.predict(Xtr)),
                       cm=confusion_matrix(d['yte'],m.predict(Xte),labels=range(7)))
        res[name].append(H)
    print(name,np.mean([h['last']['prf']['f1'] for h in res[name]]).round(4),np.mean([h['best']['prf']['f1'] for h in res[name]]).round(4),np.std([h['best']['prf']['f1'] for h in res[name]]).round(4),np.mean([h['best_epoch'] for h in res[name]]),flush=True)
save('q6',dict(res=res,cfgs=CFGS,top6=top6))
