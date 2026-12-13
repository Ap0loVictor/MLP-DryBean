from common import *
import seaborn as sns
C=plt.cm.tab10.colors; CL=['Barbunya','Bombay','Cali','Dermason','Horoz','Seker','Sira']
# ---- Q4
q=load_('q4'); F=sorted(q['frac']); N=[np.mean([h['n'] for h in q['frac'][f]]) for f in F]
def ms(f,key): v=np.array([key(h) for h in q['frac'][f]]); return v.mean(),v.std()
fig,ax=plt.subplots(1,3,figsize=(10,2.9))
for lab,k,c in [('Treino',lambda h:h['train_loss'][-1],C[0]),('Validação',lambda h:h['val_loss'][-1],C[1]),('Teste',lambda h:h['test_loss'][-1],C[2])]:
    m=np.array([ms(f,k) for f in F]); ax[0].errorbar(N,m[:,0],m[:,1],label=lab,color=c,marker='o',ms=3,capsize=2)
ax[0].set_xscale('log'); ax[0].set_xlabel('Exemplos de treino'); ax[0].set_ylabel('Perda'); ax[0].legend(fontsize=7); ax[0].set_title('Perda × tamanho')
for lab,k,c in [('Validação',lambda h:h['val_prf']['f1'],C[1]),('Teste',lambda h:h['test_prf']['f1'],C[2])]:
    m=np.array([ms(f,k) for f in F]); ax[1].errorbar(N,m[:,0],m[:,1],label=lab,color=c,marker='o',ms=3,capsize=2)
ax[1].set_xscale('log'); ax[1].set_xlabel('Exemplos de treino'); ax[1].set_ylabel('Medida-F (macro)'); ax[1].legend(fontsize=7); ax[1].set_title('Medida-F × tamanho')
m=np.array([ms(f,lambda h:h['time']) for f in F]); ax[2].errorbar(N,m[:,0],m[:,1],marker='o',ms=3,capsize=2,color=C[3]); ax[2].set_xscale('log'); ax[2].set_xlabel('Exemplos de treino'); ax[2].set_ylabel('Tempo (s)'); ax[2].set_title('Tempo de treino × tamanho')
plt.tight_layout(); plt.savefig('fig/q4_generalizacao.png',dpi=170); plt.close()
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9)); cm=plt.cm.viridis(np.linspace(0,.9,len(F)))
for i,f in enumerate(F):
    ax[0].plot(np.mean([h['train_loss'] for h in q['frac'][f]],0),color=cm[i],label=f'{int(f*100)}%'); ax[1].plot(np.mean([h['val_loss'] for h in q['frac'][f]],0),color=cm[i])
ax[0].set_title('Perda de treino'); ax[1].set_title('Perda de validação'); ax[0].legend(fontsize=6.5,ncol=2)
for a in ax: a.set_xlabel('Época'); a.set_ylabel('Perda'); a.set_ylim(.12,.45)
plt.tight_layout(); plt.savefig('fig/q4_curvas.png',dpi=170); plt.close()
qb=load_('q4b'); fig,ax=plt.subplots(1,2,figsize=(8,3))
noise=sorted(q['noise']); m=np.array([[np.mean([h['test_prf']['f1'] for h in q['noise'][p]]),np.std([h['test_prf']['f1'] for h in q['noise'][p]])] for p in noise])
ax[0].errorbar([p*100 for p in noise],m[:,0],m[:,1],marker='o',capsize=3); ax[0].set_xlabel('Ruído de rótulo no treino (%)'); ax[0].set_ylabel('Medida-F no teste (macro)'); ax[0].set_title('Qualidade: rótulos errados')
w=.27
for i,(n,v) in enumerate(qb.items()):
    r=np.mean([h['recall_cls'] for h in v],0); ax[1].bar(np.arange(7)+(i-1)*w,r,w,label=n)
ax[1].set_xticks(range(7)); ax[1].set_xticklabels(CL,rotation=35,fontsize=7); ax[1].set_ylabel('Revocação no teste'); ax[1].set_ylim(.6,1.02); ax[1].legend(fontsize=6.5,loc='lower right'); ax[1].set_title('Representatividade: classes sub-amostradas')
plt.tight_layout(); plt.savefig('fig/q4_qualidade.png',dpi=170); plt.close()
# ---- Q5
q5=load_('q5'); res=q5['res']; cols=q5['cols']; short=[c.replace('Length','').replace('ShapeFactor','SF').replace('AspectRation','AspectRatio') for c in cols]
fig,ax=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[1,1.15]})
imp=q5['imp'].mean(0); od=np.argsort(imp)
ax[0].barh([short[j] for j in od],imp[od],xerr=q5['imp'].std(0)[od],color=C[0],capsize=2); ax[0].set_xlabel('Queda da Medida-F ao permutar o atributo'); ax[0].set_title('Importância por permutação (validação)')
sns.heatmap(q5['corr'],ax=ax[1],cmap='RdBu_r',vmin=-1,vmax=1,xticklabels=short,yticklabels=short,cbar_kws={'shrink':.8}); ax[1].tick_params(labelsize=6); ax[1].set_title('Correlação (Pearson, treino)'); ax[1].grid(False)
plt.tight_layout(); plt.savefig('fig/q5_importancia.png',dpi=170); plt.close()
names=['Todos (16)','Sem redundantes (|r|≤0,95)','Top-2 (perm.)','Top-4 (perm.)','Top-6 (perm.)','Top-8 (perm.)','Top-12 (perm.)','Só dimensões (12)','Só fatores de forma (4)','16 + 8 ruído']
fig,ax=plt.subplots(1,2,figsize=(10,3.2))
v=[np.mean([h['val_prf']['f1'] for h in res[n]]) for n in names]; e=[np.std([h['val_prf']['f1'] for h in res[n]]) for n in names]
ax[0].barh(names[::-1],v[::-1],xerr=e[::-1],color=C[1],capsize=2); ax[0].set_xlim(.86,.95); ax[0].set_xlabel('Medida-F (validação)'); ax[0].tick_params(labelsize=7)
for i,n in enumerate(['Todos (16)','Top-4 (perm.)','Top-6 (perm.)','Só fatores de forma (4)','16 + 8 ruído']):
    ax[1].plot(np.mean([h['val_loss'] for h in res[n]],0),label=n,color=C[i])
ax[1].set_ylim(.17,.42); ax[1].set_xlabel('Época'); ax[1].set_ylabel('Perda de validação'); ax[1].legend(fontsize=6.5); ax[1].set_title('Convergência por subconjunto')
plt.tight_layout(); plt.savefig('fig/q5_subconjuntos.png',dpi=170); plt.close()
fig,ax=plt.subplots(figsize=(5.4,3.2)); base=np.mean([h['val_prf']['f1'] for h in res['Todos (16)']])
d_=[np.mean([h['val_prf']['f1'] for h in res['Sem '+c]])-base for c in cols]
od=np.argsort(d_); ax.barh([short[j] for j in od],[d_[j] for j in od],color=[C[3] if d_[j]<0 else C[2] for j in od]); ax.axvline(0,color='k',lw=.8); ax.set_xlabel('Δ Medida-F (validação) ao remover o atributo'); ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig('fig/q5_remocao.png',dpi=170); plt.close()
# ---- Q6
q6=load_('q6'); R=q6['res']; fig,ax=plt.subplots(2,4,figsize=(10,4.3),sharey='row')
for j,(n,v) in enumerate(R.items()):
    for k,(lab,col) in enumerate([('Treino',C[0]),('Teste',C[3])]):
        key='train' if k==0 else 'test'
        L=np.array([h[key+'_loss'] for h in v]); A=np.array([h[key+'_acc'] for h in v])*100
        ax[0,j].plot(L.mean(0),color=col,label=lab); ax[0,j].fill_between(range(L.shape[1]),L.min(0),L.max(0),color=col,alpha=.2)
        ax[1,j].plot(A.mean(0),color=col); ax[1,j].fill_between(range(L.shape[1]),A.min(0),A.max(0),color=col,alpha=.2)
    ax[0,j].set_title(n.split('|')[0]+'|'+n.split('|')[1],fontsize=7.5); ax[1,j].set_xlabel('Época'); ax[0,j].set_ylim(.12,.40); ax[1,j].set_ylim(88,95.5)
ax[0,0].set_ylabel('Perda'); ax[1,0].set_ylabel('Acurácia (%)'); ax[0,0].legend(fontsize=7); plt.tight_layout(); plt.savefig('fig/q6_curvas.png',dpi=170); plt.close()
cm=np.sum([h['best']['cm'] for h in R[list(R)[0]]],0); cmn=cm/cm.sum(1,keepdims=True)
fig,ax=plt.subplots(figsize=(4.6,3.8)); sns.heatmap(cmn,annot=True,fmt='.2f',cmap='Blues',xticklabels=CL,yticklabels=CL,ax=ax,cbar=False,annot_kws={'size':7}); ax.set_xlabel('Predito'); ax.set_ylabel('Real'); ax.set_title('Config. A – matriz de confusão normalizada (teste)',fontsize=8); ax.tick_params(labelsize=7); ax.grid(False)
plt.tight_layout(); plt.savefig('fig/q6_confusao.png',dpi=170); plt.close()
# ---- Q7
q7=load_('q7'); Fd=q7[10]['folds']; fig,ax=plt.subplots(1,3,figsize=(10,2.9))
for i,H in enumerate(Fd): ax[0].plot(H['test_loss'],color=C[0],alpha=.6,lw=1); ax[1].plot(np.array(H['test_acc'])*100,color=C[0],alpha=.6,lw=1); ax[0].plot(H['train_loss'],color=C[3],alpha=.4,lw=1)
ax[0].plot([],[],color=C[0],label='Fold de teste'); ax[0].plot([],[],color=C[3],label='Treino (9 folds)'); ax[0].legend(fontsize=7); ax[0].set_ylim(.12,.40); ax[1].set_ylim(88,95.5)
ax[0].set_xlabel('Época'); ax[0].set_ylabel('Perda'); ax[0].set_title('Perda por fold (10 folds)'); ax[1].set_xlabel('Época'); ax[1].set_ylabel('Acurácia (%)'); ax[1].set_title('Acurácia no fold de teste')
f1=[h['prf']['f1'] for h in Fd]; ac=[h['final']['acc'] for h in Fd]; ax[2].plot(range(1,11),f1,marker='o',label='Medida-F'); ax[2].plot(range(1,11),ac,marker='s',label='Acurácia'); ax[2].set_xlabel('Fold'); ax[2].set_title('Métricas por fold'); ax[2].legend(fontsize=7); ax[2].set_xticks(range(1,11))
plt.tight_layout(); plt.savefig('fig/q7_folds.png',dpi=170); plt.close()
cm=q7[10]['cm']; cmn=cm/cm.sum(1,keepdims=True); fig,ax=plt.subplots(figsize=(4.6,3.8)); sns.heatmap(cmn,annot=True,fmt='.2f',cmap='Blues',xticklabels=CL,yticklabels=CL,ax=ax,cbar=False,annot_kws={'size':7}); ax.set_xlabel('Predito'); ax.set_ylabel('Real'); ax.set_title('Matriz de confusão agregada (10 folds)',fontsize=8); ax.tick_params(labelsize=7); ax.grid(False)
plt.tight_layout(); plt.savefig('fig/q7_confusao.png',dpi=170); plt.close(); print('ok')
