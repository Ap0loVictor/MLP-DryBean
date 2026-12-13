from common import *
d=D(); SEEDS=[1,2,3,4,5]; EP=100
CFG=dict(hidden=[32,16],lr=0.01,mom=0.9,batch=64,epochs=EP)
res={}
for a in ['relu','tanh','sigmoid']:
    res[a]=[]
    for s in SEEDS:
        np.random.seed(s)
        m=MLP([16,32,16,7],a,seed=s)
        H=m.fit(d['Xtr'],d['Ytr'],epochs=EP,lr=0.01,mom=0.9,batch=64)
        res[a].append(H)
        print(a,s,round(H['train_loss'][-1],4),round(H['train_acc'][-1],4),round(H['time'],1),flush=True)
save('q1',dict(res=res,cfg=CFG,seeds=SEEDS))
