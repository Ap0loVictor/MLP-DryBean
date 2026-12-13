from common import *
import sys
L=int(sys.argv[1]); d=D(); SEEDS=[1,2,3]; EP=60
out={}
for n in range(10,101,10):
    out[(L,n)]=[]
    for s in SEEDS:
        m=MLP([16]+[n]*L+[7],'relu',seed=s)
        H=m.fit(d['Xtr'],d['Ytr'],epochs=EP,lr=0.01,mom=0.9,batch=64,evalsets={'val':(d['Xva'],d['Yva'])},stop_loss=0.001)
        H['val_last']=prf(d['yva'],m.predict(d['Xva']))
        m.restore_best(); H['val_best']=prf(d['yva'],m.predict(d['Xva']))
        H['nparams']=sum(w.size for w in m.W)+sum(b.size for b in m.b)
        out[(L,n)].append(H)
    print(L,n,np.mean([h['train_loss'][-1] for h in out[(L,n)]]).round(4),np.mean([h['val_loss'][-1] for h in out[(L,n)]]).round(4),np.mean([h['time'] for h in out[(L,n)]]).round(1),flush=True)
save(f'q3_{L}',out)
