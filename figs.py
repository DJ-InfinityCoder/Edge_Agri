from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,'font.family':'serif','axes.grid':True,'grid.alpha':.25,'savefig.dpi':300,'savefig.bbox':'tight'})
A=json.load(open('results/edge_D1.json')); B=json.load(open('results/edge_D2.json'))
# fig1 dataset
d1=pd.read_csv(DATA_DIR / "Crop_recommendation.csv"); d2,_,_,_=load2()
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7),gridspec_kw={'width_ratios':[1,1.15]})
c=d1[F1].corr(); im=ax[0].imshow(c,cmap='RdBu_r',vmin=-1,vmax=1); ax[0].grid(False)
lab=['N','P','K','Temp','Hum','pH','Rain']; ax[0].set_xticks(range(7)); ax[0].set_yticks(range(7)); ax[0].set_xticklabels(lab); ax[0].set_yticklabels(lab)
for i in range(7):
    for j in range(7): ax[0].text(j,i,f'{c.values[i,j]:.2f}',ha='center',va='center',fontsize=5.5,color='k' if abs(c.values[i,j])<.6 else 'w')
plt.colorbar(im,ax=ax[0],fraction=.046,pad=.03); ax[0].set_title('(a) D1: feature correlation (Pearson)')
vc=d2.Fertilizer.value_counts()[::-1]; ax[1].barh(range(len(vc)),vc.values,color='#3b7ea1'); ax[1].set_yticks(range(len(vc))); ax[1].set_yticklabels(vc.index,fontsize=5.5)
ax[1].set_xscale('log'); ax[1].set_xlabel('samples (log scale)'); ax[1].set_title('(b) D2: fertilizer class distribution')
plt.tight_layout(); plt.savefig('figs/figure1.png'); plt.close()
# fig pareto
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
G=A['grid']
for T,m in zip([1,3,5,10,20,50,100],'o^svDP*'):
    gg=sorted([g for g in G if g['T']==T],key=lambda g:g['bytes'])
    ax[0].plot([g['bytes']/1024 for g in gg],[g['qtest']*100 for g in gg],marker=m,ms=3.5,lw=.8,label=f'T={T}')
G=B['grid']; dt=[g for g in G if g['kind']=='DT']
ax[1].scatter([g['bytes']/1024 for g in dt],[g['qtest']*100 for g in dt],s=12,marker='o',color='#2980b9',label='single tree (DT)')
for T,m,c in zip([3,5,10,20],'^sDP',['#e67e22','#27ae60','#8e44ad','#7f8c8d']):
    gg=[g for g in G if g['kind']=='RF' and g['T']==T]
    ax[1].scatter([g['bytes']/1024 for g in gg],[g['qtest']*100 for g in gg],s=14,marker=m,color=c,label=f'forest T={T}')
for a,R_,t in [(ax[0],A,'(a) D1 crop recommendation'),(ax[1],B,'(b) D2 fertilizer recommendation')]:
    s_=R_['sel']; a.scatter([s_['bytes']/1024],[s_['qtest']*100],s=150,facecolors='none',edgecolors='r',linewidths=1.5,zorder=5,label='selected')
    a.axvline(256,color='gray',ls='--',lw=.8); a.set_xscale('log'); a.set_xlabel('model size in flash (KB, quantised)'); a.set_ylabel('test accuracy (%)'); a.set_title(t)
ax[0].legend(ncol=2,loc='lower right'); ax[1].legend(loc='lower right',fontsize=5.5)
plt.tight_layout(); plt.savefig('figs/pareto.png'); plt.close()
# fig gating+noise
fig,ax=plt.subplots(1,3,figsize=(7.2,2.4))
g=A['gate']; ax[0].plot([x['off']*100 for x in g],[x['acc']*100 for x in g],'o-',ms=3,color='#c0392b')
ax[0].axhline(A['edge_acc']*100,color='gray',ls=':',lw=1,label='edge only'); ax[0].axhline(A['cloud_acc']*100,color='k',ls='--',lw=1,label='cloud only')
ax[0].set_xlabel('samples offloaded to cloud (%)'); ax[0].set_ylabel('accuracy (%)'); ax[0].set_title('(a) confidence-gated offloading'); ax[0].legend(loc='lower right')
ks=A['ks']; sty={'Edge forest (clean)':('#c0392b','-'),'Edge forest (noise-aug)':('#e67e22','-'),'Edge forest (noise+mask-aug)':('#8e44ad','-'),'Random Forest (300)':('k','--'),'SVM (RBF)':('#2980b9',':'),'k-NN':('#27ae60',':')}
for n,v in A['noise'].items(): ax[1].plot(ks,[a*100 for a,_ in v],color=sty[n][0],ls=sty[n][1],marker='o',ms=2.5,label=n.replace('Edge forest','Edge'))
ax[1].set_xlabel(r'noise level $\kappa$ ($\sigma=\kappa\cdot$ feature std)'); ax[1].set_ylabel('accuracy (%)'); ax[1].set_title('(b) additive sensor noise'); ax[1].legend(fontsize=5.2,loc='lower left')
names=['N','P','K','Temp','Hum','pH','Rain']; w=.2; xs=np.arange(7)
for i,n in enumerate(['Edge forest (clean)','Edge forest (noise+mask-aug)','Random Forest (300)']):
    ax[2].bar(xs+(i-1)*w,[a*100 for a in A['miss'][n]['single']],w,label=n.replace('Edge forest','Edge'),color=sty[n][0])
ax[2].set_xticks(xs); ax[2].set_xticklabels(names); ax[2].set_ylabel('accuracy (%)'); ax[2].set_ylim(55,100); ax[2].set_title('(c) single-sensor failure'); ax[2].legend(fontsize=5.2,loc='lower left')
plt.tight_layout(); plt.savefig('figs/robust.png'); plt.close()
# fig fed + subset
fig,ax=plt.subplots(1,2,figsize=(7.2,2.3))
al=['100','1.0','0.5','0.1']; xs=np.arange(4); w=.27
ax[0].bar(xs-w,[A['fed'][a]['local'][0]*100 for a in al],w,yerr=[A['fed'][a]['local'][1]*100 for a in al],label='local only',color='#bbb')
ax[0].bar(xs,[A['fed'][a]['fed'][0]*100 for a in al],w,yerr=[A['fed'][a]['fed'][1]*100 for a in al],label='federated tree union',color='#2980b9')
ax[0].bar(xs+w,[A['fed_central']*100]*4,w,label='centralised',color='#27ae60')
ax[0].set_xticks(xs); ax[0].set_xticklabels([r'$\alpha$='+a for a in al]); ax[0].set_ylabel('accuracy (%)'); ax[0].set_title('(a) federation under label skew (10 clients)'); ax[0].legend(loc='lower left')
sb=A['subsets']; ks_=sorted(int(k) for k in sb); ax[1].plot(ks_,[sb[str(k)]['cv']*100 for k in ks_],'o-',color='#8e44ad')
for k in ks_:
    if k in(3,5): ax[1].annotate('+'.join(f.replace('temperature','T').replace('humidity','H').replace('rainfall','R') for f in sb[str(k)]['feats']),(k,sb[str(k)]['cv']*100),textcoords='offset points',xytext=(2,-12),fontsize=5.5)
ax[1].set_xlabel('number of sensors'); ax[1].set_ylabel('5-fold CV accuracy (%)'); ax[1].set_title('(b) best sensor subset per size')
plt.tight_layout(); plt.savefig('figs/fedsub.png'); plt.close()
# confusion D2
C=np.load('results/d2_conf.npy').astype(float); Cn=C/np.maximum(C.sum(1,keepdims=True),1)
fig,ax=plt.subplots(figsize=(3.5,3.3)); im=ax.imshow(Cn,cmap='Blues',vmin=0,vmax=1); ax.grid(False)
fc=B['fcls']; short=[f.replace(' NPK','').replace('Magnesium Sulphate','MgSO4').replace('Chilated Micronutrient','Micronut.').replace('Ammonium Sulphate','AmmSO4').replace('Ferrous Sulphate','FeSO4').replace('Hydrated Lime','Lime').replace('White Potash','W.Potash') for f in fc]
ax.set_xticks(range(len(fc))); ax.set_yticks(range(len(fc))); ax.set_xticklabels(short,rotation=90,fontsize=4.8); ax.set_yticklabels(short,fontsize=4.8)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); plt.colorbar(im,fraction=.046,pad=.03); plt.tight_layout(); plt.savefig('figs/conf_d2.png'); plt.close()
print('figs ok')
