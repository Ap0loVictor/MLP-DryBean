from common import *
from sklearn.model_selection import train_test_split
d=D(); SEEDS=[1,2,3,4,5]; EP=60; HID=[90]; LR,MO=0.01,0.9
ev={'val':(d['Xva'],d['Yva']),'test':(d['Xte'],d['Yte'])}
def run(idx,seed,Ytr=None):
    Ytr=d['Ytr'][idx] if Ytr is None else Ytr
    m=MLP([16]+HID+[7],'relu',seed=seed)
    H=m.fit(d['Xtr'][idx],Ytr,epochs=EP,lr=LR,mom=MO,batch=64,evalsets=ev)
    H['val_prf']=prf(d['yva'],m.predict(d['Xva'])); H['test_prf']=prf(d['yte'],m.predict(d['Xte']))
    H['n']=len(idx); H['n_classes_present']=len(np.unique(d['ytr'][idx])); return H
out={'frac':{},'random':{},'noise':{}}
N=len(d['ytr']); allidx=np.arange(N)
for f in [0.05,0.1,0.2,0.4,0.6,0.8,1.0]:
    out['frac'][f]=[]
    for s in SEEDS:
        idx=allidx if f==1.0 else train_test_split(allidx,train_size=f,stratify=d['ytr'],random_state=s)[0]
        out['frac'][f].append(run(idx,s))
    print('frac',f,np.mean([h['test_prf']['f1'] for h in out['frac'][f]]).round(4),flush=True)
for f in [0.05,0.1,0.2]:
    out['random'][f]=[]
    for s in SEEDS:
        rng=np.random.RandomState(100+s); idx=rng.choice(N,int(f*N),replace=False)
        out['random'][f].append(run(idx,s))
    print('random',f,np.mean([h['test_prf']['f1'] for h in out['random'][f]]).round(4),np.mean([h['n_classes_present'] for h in out['random'][f]]),flush=True)
for p in [0.0,0.05,0.1,0.2,0.3,0.4]:
    out['noise'][p]=[]
    for s in SEEDS:
        rng=np.random.RandomState(200+s); y=d['ytr'].copy(); k=int(p*N); fl=rng.choice(N,k,replace=False)
        y[fl]=(y[fl]+rng.randint(1,7,k))%7
        out['noise'][p].append(run(allidx,s,Ytr=onehot(y)))
    print('noise',p,np.mean([h['test_prf']['f1'] for h in out['noise'][p]]).round(4),flush=True)
save('q4',out)
