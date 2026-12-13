import numpy as np, time, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

CLASSES = ['BARBUNYA','BOMBAY','CALI','DERMASON','HOROZ','SEKER','SIRA']
def load():
    d = pd.read_csv('bean.csv', sep=';', encoding='utf-8-sig')
    X = d.drop(columns='Class'); y = d['Class'].map({c:i for i,c in enumerate(CLASSES)}).values
    return X, y

def split(X, y, seed=42):
    """70/15/15 estratificado"""
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=seed)
    return Xtr, Xva, Xte, ytr, yva, yte

def zscore(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0)+1e-12
    return [(Xtr-mu)/sd] + [(o-mu)/sd for o in others]

def onehot(y, k=7): 
    Y = np.zeros((len(y), k)); Y[np.arange(len(y)), y] = 1; return Y

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e/e.sum(1, keepdims=True)

def act(name, z):
    if name=='relu': return np.maximum(z,0)
    if name=='tanh': return np.tanh(z)
    if name=='sigmoid': return 1/(1+np.exp(-np.clip(z,-60,60)))
def dact(name, a, z):
    if name=='relu': return (z>0).astype(z.dtype)
    if name=='tanh': return 1-a*a
    if name=='sigmoid': return a*(1-a)

class MLP:
    def __init__(self, sizes, activation='relu', seed=0):
        self.rng = np.random.RandomState(seed); self.sizes=sizes; self.a=activation
        self.W=[]; self.b=[]
        for i in range(len(sizes)-1):
            fan_in, fan_out = sizes[i], sizes[i+1]
            if activation=='relu': s = np.sqrt(2/fan_in)          # He
            else: s = np.sqrt(2/(fan_in+fan_out))                  # Xavier
            self.W.append(self.rng.randn(fan_in, fan_out)*s); self.b.append(np.zeros(fan_out))
    def forward(self, X, keep=False):
        As=[X]; Zs=[]
        h=X
        for i in range(len(self.W)-1):
            z=h@self.W[i]+self.b[i]; h=act(self.a,z); Zs.append(z); As.append(h)
        out = softmax(h@self.W[-1]+self.b[-1]); As.append(out)
        return (out, As, Zs) if keep else out
    def loss_acc(self, X, Y):
        P = self.forward(X)
        return -np.mean(np.sum(Y*np.log(P+1e-12),1)), np.mean(P.argmax(1)==Y.argmax(1))
    def fit(self, Xtr, Ytr, epochs=100, lr=0.01, mom=0.9, batch=64, evalsets=None, stop_loss=None, verbose=False):
        """SGD + momento clássico. evalsets: dict nome->(X,Y). Registra loss/acc por época."""
        H = {'epoch_time':[]}
        for k in ['train']+list(evalsets or {}): H[k+'_loss']=[]; H[k+'_acc']=[]
        vW=[np.zeros_like(w) for w in self.W]; vb=[np.zeros_like(b) for b in self.b]
        n=len(Xtr); t0=time.time(); H['epochs_to_stop']=None; best=np.inf; H['best_epoch']=None; self.best=None
        for ep in range(epochs):
            idx=self.rng.permutation(n)
            for s in range(0,n,batch):
                bi=idx[s:s+batch]; Xb=Xtr[bi]; Yb=Ytr[bi]
                out,As,Zs=self.forward(Xb,keep=True)
                d=(out-Yb)/len(bi)
                for l in range(len(self.W)-1,-1,-1):
                    gW=As[l].T@d; gb=d.sum(0)
                    if l>0: d=(d@self.W[l].T)*dact(self.a,As[l],Zs[l-1])
                    vW[l]=mom*vW[l]-lr*gW; vb[l]=mom*vb[l]-lr*gb
                    self.W[l]+=vW[l]; self.b[l]+=vb[l]
            l_,a_=self.loss_acc(Xtr,Ytr); H['train_loss'].append(l_); H['train_acc'].append(a_)
            for k,(X,Y) in (evalsets or {}).items():
                l_,a_=self.loss_acc(X,Y); H[k+'_loss'].append(l_); H[k+'_acc'].append(a_)
            if evalsets and 'val' in evalsets and H['val_loss'][-1]<best:
                best=H['val_loss'][-1]; H['best_epoch']=ep+1; self.best=([w.copy() for w in self.W],[b.copy() for b in self.b])
            H['epoch_time'].append(time.time()-t0)
            if not np.isfinite(H['train_loss'][-1]): break
            if stop_loss and H['train_loss'][-1]<=stop_loss: H['epochs_to_stop']=ep+1; break
        H['time']=time.time()-t0; return H
    def restore_best(self):
        if self.best is not None: self.W,self.b=[w.copy() for w in self.best[0]],[b.copy() for b in self.best[1]]
    def predict(self,X): return self.forward(X).argmax(1)

def prf(y, p):
    return dict(prec=precision_score(y,p,average='macro',zero_division=0),
                rec=recall_score(y,p,average='macro',zero_division=0),
                f1=f1_score(y,p,average='macro',zero_division=0))

def prepare(seed=42):
    X,y=load(); Xtr,Xva,Xte,ytr,yva,yte=split(X,y,seed)
    cols=list(X.columns)
    Xtr_,Xva_,Xte_=zscore(Xtr.values,Xva.values,Xte.values)
    return dict(Xtr=Xtr_,Xva=Xva_,Xte=Xte_,ytr=ytr,yva=yva,yte=yte,Ytr=onehot(ytr),Yva=onehot(yva),Yte=onehot(yte),cols=cols,
                raw=(Xtr,Xva,Xte))
