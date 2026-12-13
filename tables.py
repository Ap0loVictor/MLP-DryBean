from common import *
import json
def f(x,n=4): return f'{x:.{n}f}'.replace('.',',')
def pm(v,n=4): v=np.array(v); return f'{f(v.mean(),n)} ± {f(v.std(),n)}'
T={}
q=load_('q1')
rows=[]
for i,s in enumerate(q['seeds']):
    H=q['res']['relu'][i]; rows.append([str(s),f(H['train_loss'][-1]),f(H['train_acc'][-1]*100,2)+'%',str(int(np.argmax(np.array(H['train_loss'])<=.2))+1),f(H['time'],1)])
R=q['res']['relu']
rows.append(['Média ± dp',pm([h['train_loss'][-1] for h in R]),f(np.mean([h['train_acc'][-1] for h in R])*100,2)+' ± '+f(np.std([h['train_acc'][-1] for h in R])*100,2)+'%',f(np.mean([int(np.argmax(np.array(h['train_loss'])<=.2))+1 for h in R]),1),f(np.mean([h['time'] for h in R]),1)])
T['q1']=rows
rows=[]
for a,nm in [('relu','ReLU'),('tanh','tanh'),('sigmoid','Sigmoide')]:
    R=q['res'][a]; rows.append([nm,pm([h['train_loss'][-1] for h in R]),f(np.mean([h['train_acc'][-1] for h in R])*100,2)+'%',f(np.mean([int(np.argmax(np.array(h['train_loss'])<=.2))+1 for h in R]),1)])
T['q1b']=rows
r=load_('q2'); res=r['res']
def ep_to(H,th):
    a=np.array(H['train_loss']); i=np.where(a<=th)[0]; return i[0]+1 if len(i) else None
rows=[]
for lr in r['LRS']:
    for mo in r['MOMS']:
        v=res[(lr,mo)]
        def e(th):
            x=[ep_to(h,th) for h in v]; return '—' if all(y is None for y in x) else (f(np.mean([y for y in x if y is not None]),1)+('' if all(y is not None for y in x) else '*'))
        tl=[h['train_loss'][-1] for h in v]; st='Diverge' if np.mean(tl)>0.5 else ('Instável' if np.std(tl)>0.01 else 'Estável')
        rows.append([f(lr,3),f(mo,1),'não atingiu',e(.20),e(.16),pm(tl,4),f(np.mean([min(h['val_loss']) for h in v]),4),st])
T['q2']=rows
r3={}
for L in (1,2,3): r3.update(load_(f'q3_{L}'))
rows=[]
for k,v in sorted(r3.items()):
    rows.append([str(k[0]),str(k[1]),str(v[0]['nparams']),f(np.mean([h['train_loss'][-1] for h in v])),f(np.mean([h['val_loss'][-1] for h in v])),f(np.mean([h['val_last']['f1'] for h in v])),f(np.mean([h['time'] for h in v]),1),f(np.mean([h['best_epoch'] for h in v]),0)])
T['q3']=rows
q4=load_('q4'); rows=[]
for fr,v in sorted(q4['frac'].items()):
    g=lambda k:[k(h) for h in v]
    rows.append([f'{int(fr*100)}%',str(v[0]['n']),pm(g(lambda h:h['train_loss'][-1]),3),pm(g(lambda h:h['val_loss'][-1]),3),pm(g(lambda h:h['test_loss'][-1]),3),f(np.mean(g(lambda h:h['val_acc'][-1]))*100,2)+'%',pm(g(lambda h:h['val_prf']['f1']),4),pm(g(lambda h:h['test_prf']['f1']),4),f(np.mean(g(lambda h:h['time'])),2)])
T['q4']=rows
rows=[]
for fr in (0.05,0.1,0.2):
    s=q4['frac'][fr]; ra=q4['random'][fr]; rows.append([f'{int(fr*100)}%',pm([h['test_prf']['f1'] for h in s],4),pm([h['test_prf']['f1'] for h in ra],4),pm([h['test_loss'][-1] for h in s],3),pm([h['test_loss'][-1] for h in ra],3)])
T['q4b']=rows
rows=[]
for p,v in sorted(q4['noise'].items()): rows.append([f'{int(p*100)}%',pm([h['train_loss'][-1] for h in v],3),pm([h['test_loss'][-1] for h in v],3),f(np.mean([h['test_acc'][-1] for h in v])*100,2)+'%',pm([h['test_prf']['f1'] for h in v],4)])
T['q4c']=rows
qb=load_('q4b'); CL=['Barbunya','Bombay','Cali','Dermason','Horoz','Seker','Sira']; rows=[]
for n,v in qb.items(): rows.append([n,str(v[0]['n']),pm([h['test_prf']['f1'] for h in v],4),f(np.mean([h['recall_cls'][0] for h in v])*100,1)+'%',f(np.mean([h['recall_cls'][1] for h in v])*100,1)+'%'])
T['q4d']=rows
q5=load_('q5'); res5=q5['res']; rows=[]
for n,v in res5.items():
    rows.append([n,str(v[0]['nfeat']),pm([h['train_loss'][-1] for h in v],3),pm([h['val_loss'][-1] for h in v],3),f(np.mean([h['val_acc'][-1] for h in v])*100,2)+'%',f(np.mean([h['val_prf']['f1'] for h in v]),4),f(np.mean([h['test_prf']['f1'] for h in v]),4),f(np.mean([h['time'] for h in v]),2)])
T['q5']=rows
T['q5imp']=[[q5['cols'][j],f(q5['imp'].mean(0)[j],4)] for j in q5['order']]
q6=load_('q6'); rows=[]
for n,v in q6['res'].items():
    g=lambda k:[k(h) for h in v]; b=lambda k:pm(g(lambda h:h['best'][k[0]][k[1]]) if isinstance(k,tuple) else 0)
    rows.append([n.split(':')[0],pm(g(lambda h:h['best']['train'][0]),3),pm(g(lambda h:h['best']['test'][0]),3),f(np.mean(g(lambda h:h['best']['train'][1]))*100,2)+'%',f(np.mean(g(lambda h:h['best']['test'][1]))*100,2)+'%',pm(g(lambda h:h['best']['prf']['prec']),4),pm(g(lambda h:h['best']['prf']['rec']),4),pm(g(lambda h:h['best']['prf']['f1']),4)])
T['q6']=rows
rows=[]
for n,v in q6['res'].items(): rows.append([n.split(':')[0],f(np.mean([h['best_epoch'] for h in v]),1),f(np.mean([h['last']['test'][0] for h in v]),4),f(np.mean([h['last']['prf']['f1'] for h in v]),4),f(np.mean([h['best']['test'][0] for h in v]),4),f(np.mean([h['best']['prf']['f1'] for h in v]),4),f(np.mean([h['time'] for h in v]),2)])
T['q6b']=rows
q7=load_('q7'); F=q7[10]['folds']; rows=[]
for i,h in enumerate(F): rows.append([str(i+1),f(h['final']['train_loss']),f(h['final']['loss']),f(h['final']['acc']*100,2)+'%',f(h['prf']['prec']),f(h['prf']['rec']),f(h['prf']['f1'])])
def col(fn): return np.array([fn(h) for h in F])
fns=[lambda h:h['final']['train_loss'],lambda h:h['final']['loss'],lambda h:h['final']['acc'],lambda h:h['prf']['prec'],lambda h:h['prf']['rec'],lambda h:h['prf']['f1']]
rows.append(['Média']+[f(col(x).mean()*(100 if i==2 else 1),4 if i!=2 else 2)+('%' if i==2 else '') for i,x in enumerate(fns)])
rows.append(['Desvio-padrão']+[f(col(x).std(ddof=1)*(100 if i==2 else 1),4 if i!=2 else 2)+(' p.p.' if i==2 else '') for i,x in enumerate(fns)])
rows.append(['Variância']+[f(col(x).var(ddof=1)*(1 if i!=2 else 1e4),7 if i!=2 else 4) if i!=2 else f(col(x).var(ddof=1),7) for i,x in enumerate(fns)])
T['q7']=rows
rows=[]
for c,n in enumerate(CL): rows.append([n,f(np.mean([h['f1_cls'][c] for h in F]),3),f(np.std([h['f1_cls'][c] for h in F],ddof=1),3)])
T['q7c']=rows
F5=q7[5]['folds']; T['q7k5']=[[ 'k = 5',f(np.mean([h['final']['loss'] for h in F5])),f(np.std([h['final']['loss'] for h in F5],ddof=1)),f(np.mean([h['prf']['f1'] for h in F5])),f(np.std([h['prf']['f1'] for h in F5],ddof=1))],['k = 10',f(np.mean([h['final']['loss'] for h in F])),f(np.std([h['final']['loss'] for h in F],ddof=1)),f(np.mean([h['prf']['f1'] for h in F])),f(np.std([h['prf']['f1'] for h in F],ddof=1))]]
json.dump(T,open('tables.json','w'),ensure_ascii=False,indent=0)
for k in ('q6','q6b','q7','q5','q1','q1b'): print(k); [print(r) for r in T[k]]
