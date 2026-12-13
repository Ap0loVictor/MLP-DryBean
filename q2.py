from common import *
d=D(); LRS=[0.001,0.01,0.05,0.1,0.5]; MOMS=[0.0,0.5,0.7,0.9]; SEEDS=[1,2,3]; EP=150
res={}
for lr in LRS:
    for mo in MOMS:
        res[(lr,mo)]=[]
        for s in SEEDS:
            m=MLP([16,32,16,7],'relu',seed=s)
            H=m.fit(d['Xtr'],d['Ytr'],epochs=EP,lr=lr,mom=mo,batch=64,evalsets={'val':(d['Xva'],d['Yva'])},stop_loss=0.001)
            res[(lr,mo)].append(H)
        print(lr,mo,np.mean([h['train_loss'][-1] for h in res[(lr,mo)]]).round(4),flush=True)
save('q2',dict(res=res,LRS=LRS,MOMS=MOMS,SEEDS=SEEDS,EP=EP))
