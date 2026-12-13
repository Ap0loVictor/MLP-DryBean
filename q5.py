from common import *
d=D(); cols=d['cols']; SEEDS=[1,2,3]; EP=60
Xtr,Xva,Xte=d['Xtr'],d['Xva'],d['Xte']
corr=np.corrcoef(Xtr.T)
# importancia por permutacao (F1 macro na validacao), modelo c/ 16 atributos
imp=np.zeros((len(SEEDS),16)); base=[]
for si,s in enumerate(SEEDS):
    m=MLP([16,90,7],'relu',seed=s); m.fit(Xtr,d['Ytr'],epochs=EP,lr=0.01,mom=0.9,batch=64)
    b=prf(d['yva'],m.predict(Xva))['f1']; base.append(b); rng=np.random.RandomState(s)
    for j in range(16):
        dr=[]
        for r in range(5):
            Xp=Xva.copy(); Xp[:,j]=rng.permutation(Xp[:,j]); dr.append(b-prf(d['yva'],m.predict(Xp))['f1'])
        imp[si,j]=np.mean(dr)
impm=imp.mean(0); order=np.argsort(-impm)
print([ (cols[j],round(impm[j],4)) for j in order])
# redundancia
keep=[]
for j in range(16):
    if all(abs(corr[j,k])<=0.95 for k in keep): keep.append(j)
print('sem redundantes',[cols[j] for j in keep])
subsets={'Todos (16)':list(range(16)),'Sem redundantes (|r|≤0,95)':keep}
for k in [2,4,6,8,10,12]: subsets[f'Top-{k} (perm.)']=sorted(order[:k].tolist())
subsets['Só dimensões (12)']=list(range(12)); subsets['Só fatores de forma (4)']=list(range(12,16))
for j in range(16): subsets[f'Sem {cols[j]}']=[k for k in range(16) if k!=j]
rng0=np.random.RandomState(7); noise_tr=rng0.randn(len(Xtr),8); noise_va=rng0.randn(len(Xva),8); noise_te=rng0.randn(len(Xte),8)
res={}
def run(name,A,B,C):
    res[name]=[]
    for s in SEEDS:
        m=MLP([A.shape[1],90,7],'relu',seed=s)
        H=m.fit(A,d['Ytr'],epochs=EP,lr=0.01,mom=0.9,batch=64,evalsets={'val':(B,d['Yva']),'test':(C,d['Yte'])})
        H['val_prf']=prf(d['yva'],m.predict(B)); H['test_prf']=prf(d['yte'],m.predict(C)); H['nfeat']=A.shape[1]; res[name].append(H)
    print(name,A.shape[1],np.mean([h['val_prf']['f1'] for h in res[name]]).round(4),np.mean([h['val_loss'][-1] for h in res[name]]).round(4),flush=True)
for n,idx in subsets.items(): run(n,Xtr[:,idx],Xva[:,idx],Xte[:,idx])
run('16 + 8 ruído',np.hstack([Xtr,noise_tr]),np.hstack([Xva,noise_va]),np.hstack([Xte,noise_te]))
save('q5',dict(res=res,imp=imp,order=order,corr=corr,keep=keep,subsets=subsets,cols=cols,base=base))
