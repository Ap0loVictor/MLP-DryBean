from common import *
from sklearn.metrics import recall_score
d=D(); EP=60; ev={'val':(d['Xva'],d['Yva']),'test':(d['Xte'],d['Yte'])}
out={}
for name,keep in [('Representativo (100%)',{}),('Bombay e Barbunya a 10%',{1:.1,0:.1}),('Bombay e Barbunya a 3%',{1:.03,0:.03})]:
    out[name]=[]
    for s in [1,2,3,4,5]:
        rng=np.random.RandomState(300+s); idx=[]
        for c in range(7):
            ci=np.where(d['ytr']==c)[0]; f=keep.get(c,1.0); idx+=list(rng.choice(ci,max(1,int(f*len(ci))),replace=False))
        idx=np.array(idx); m=MLP([16,90,7],'relu',seed=s)
        H=m.fit(d['Xtr'][idx],d['Ytr'][idx],epochs=EP,lr=0.01,mom=0.9,batch=64,evalsets=ev)
        p=m.predict(d['Xte']); H['test_prf']=prf(d['yte'],p); H['recall_cls']=recall_score(d['yte'],p,average=None); H['n']=len(idx)
        out[name].append(H)
    print(name,out[name][0]['n'],np.mean([h['test_prf']['f1'] for h in out[name]]).round(4),np.mean([h['recall_cls'] for h in out[name]],0).round(3))
save('q4b',out)
