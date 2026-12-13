from common import *
import seaborn as sns
C=plt.cm.tab10.colors
# ---- Q1
q=load_('q1'); R=q['res']['relu']; ep=np.arange(1,101)
fig,ax=plt.subplots(1,2,figsize=(7.2,3))
for i,H in enumerate(R):
    ax[0].plot(ep,H['train_loss'],color=C[i],label=f'Seed {q["seeds"][i]}'); ax[1].plot(ep,np.array(H['train_acc'])*100,color=C[i])
ax[0].set_yscale('log'); ax[0].set_xlabel('Época'); ax[0].set_ylabel('Perda (entropia cruzada)'); ax[0].set_title('Perda de treinamento'); ax[0].legend(fontsize=7)
ax[1].set_xlabel('Época'); ax[1].set_ylabel('Acurácia (%)'); ax[1].set_title('Acurácia de treinamento'); ax[1].set_ylim(85,96)
plt.tight_layout(); plt.savefig('fig/q1_curvas.png',dpi=170); plt.close()
fig,ax=plt.subplots(1,2,figsize=(7.2,3))
for i,a in enumerate(['relu','tanh','sigmoid']):
    L=np.array([h['train_loss'] for h in q['res'][a]]); A=np.array([h['train_acc'] for h in q['res'][a]])*100
    for k,(M,axx) in enumerate(zip((L,A),ax)):
        axx.plot(ep,M.mean(0),color=C[i],label={'relu':'ReLU','tanh':'tanh','sigmoid':'Sigmoide'}[a]); axx.fill_between(ep,M.min(0),M.max(0),color=C[i],alpha=.2)
ax[0].set_yscale('log'); ax[0].set_xlabel('Época'); ax[0].set_ylabel('Perda'); ax[0].set_title('Perda (média e min–máx, 5 seeds)'); ax[0].legend(fontsize=7)
ax[1].set_xlabel('Época'); ax[1].set_ylabel('Acurácia (%)'); ax[1].set_title('Acurácia (média e min–máx)'); ax[1].set_ylim(85,96)
plt.tight_layout(); plt.savefig('fig/q1_ativacoes.png',dpi=170); plt.close()
# ---- Q2
r=load_('q2'); res=r['res']; LRS,MOMS=r['LRS'],r['MOMS']
def ep_to(H,th):
    a=np.array(H['train_loss']); i=np.where(a<=th)[0]; return i[0]+1 if len(i) else np.nan
fig,ax=plt.subplots(1,5,figsize=(10,2.7),sharey=True)
for j,lr in enumerate(LRS):
    for i,mo in enumerate(MOMS):
        L=np.mean([np.array(h['train_loss']) for h in res[(lr,mo)]],0); ax[j].plot(np.arange(1,len(L)+1),L,color=C[i],label=f'm={mo}')
    ax[j].set_yscale('log'); ax[j].set_title(f'lr = {lr}'); ax[j].set_xlabel('Época'); ax[j].axhline(0.001,color='k',ls=':',lw=.8)
ax[0].set_ylabel('Perda de treino'); ax[0].legend(fontsize=6.5); plt.tight_layout(); plt.savefig('fig/q2_curvas.png',dpi=170); plt.close()
fig,ax=plt.subplots(1,3,figsize=(10,2.9))
for a,(f,t,fmt) in zip(ax,[(lambda v:np.nanmean([ep_to(h,.16) for h in v]),'Épocas até perda de treino ≤ 0,16','.0f'),(lambda v:np.mean([min(h['val_loss']) for h in v]),'Menor perda de validação','.3f'),(lambda v:np.std([h['train_loss'][-1] for h in v]),'Desvio-padrão da perda final (truncado em 0,05)','.3f')]):
    M=np.array([[f(res[(lr,mo)]) for mo in MOMS] for lr in LRS],float)
    if 'Desvio' in t: M=np.minimum(M,0.05)
    sns.heatmap(M,annot=True,fmt=fmt,cmap='viridis_r',ax=a,xticklabels=MOMS,yticklabels=LRS,cbar=False,annot_kws={'size':7}); a.set_xlabel('Momento'); a.set_ylabel('Taxa de aprendizado'); a.set_title(t,fontsize=8); a.grid(False)
plt.tight_layout(); plt.savefig('fig/q2_heatmaps.png',dpi=170); plt.close()
# ---- Q3
r3={}
for L in (1,2,3): r3.update(load_(f'q3_{L}'))
NS=list(range(10,101,10))
def M(f): return np.array([[np.mean([f(h) for h in r3[(L,n)]]) for n in NS] for L in (1,2,3)])
fig,ax=plt.subplots(2,2,figsize=(7.4,4.6))
for a,(m,t,fmt,cm) in zip(ax.ravel(),[(M(lambda h:h['train_loss'][-1]),'Perda de treino final','.3f','viridis_r'),(M(lambda h:h['val_loss'][-1]),'Perda de validação final','.3f','viridis_r'),(M(lambda h:h['val_last']['f1']),'Medida-F (validação)','.3f','viridis'),(M(lambda h:h['time']),'Tempo de treino (s)','.1f','viridis_r')]):
    sns.heatmap(m,annot=True,fmt=fmt,cmap=cm,ax=a,xticklabels=NS,yticklabels=[1,2,3],cbar=False,annot_kws={'size':6.5}); a.set_xlabel('Neurônios por camada'); a.set_ylabel('Camadas ocultas'); a.set_title(t,fontsize=9); a.grid(False)
plt.tight_layout(); plt.savefig('fig/q3_heatmaps.png',dpi=170); plt.close()
sel=[(1,90),(2,90),(3,50),(1,80)]; show=[(1,10),(1,90),(3,100),(3,50)]
fig,ax=plt.subplots(1,4,figsize=(10,2.8),sharey=True)
for a,k in zip(ax,show):
    tl=np.mean([h['train_loss'] for h in r3[k]],0); vl=np.mean([h['val_loss'] for h in r3[k]],0); e=np.arange(1,61)
    a.plot(e,tl,label='Treino'); a.plot(e,vl,label='Validação'); a.set_title(f'{k[0]} camada(s) × {k[1]} neurônios',fontsize=8.5); a.set_xlabel('Época')
ax[0].set_ylabel('Perda'); ax[0].legend(fontsize=7); ax[0].set_ylim(.12,.40); plt.tight_layout(); plt.savefig('fig/q3_curvas.png',dpi=170); plt.close()
# scatter tempo x perda val
fig,ax=plt.subplots(figsize=(4.6,3.1))
for L in (1,2,3):
    ax.scatter([np.mean([h['time'] for h in r3[(L,n)]]) for n in NS],[np.mean([h['val_loss'][-1] for h in r3[(L,n)]]) for n in NS],label=f'{L} camada(s)',s=22,color=C[L-1])
ax.set_xlabel('Tempo médio de treino (s)'); ax.set_ylabel('Perda de validação final'); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig('fig/q3_tempo.png',dpi=170); plt.close()
print('ok')
