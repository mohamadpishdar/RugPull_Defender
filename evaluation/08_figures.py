"""Figures 2 to 6 of the paper, written as vector PDF files to results/figures/.

Colours follow the Okabe-Ito palette, and every series also has its own marker or line style,
so the figures stay readable in greyscale and for colour-blind readers. Run the scripts 01 to 04
first; this script reads their outputs and recomputes the operating-point curves.
"""
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'pdf.fonttype':42,'axes.grid':True,'grid.color':'#e3e3e3','grid.linewidth':0.5,'axes.axisbelow':True})
C={'TF-IDF':'#0072B2','Forta/CRPWarner cascade':'#E69F00','Bytecode cascade':'#009E73','Bytecode n-gram':'#CC79A7','CodeBERT':'#555555'}
MK={'TF-IDF':'o','Forta/CRPWarner cascade':'s','Bytecode cascade':'^','Bytecode n-gram':'D','CodeBERT':'v'}
OUT=os.path.join(RESULTS,'figures')+os.sep; os.makedirs(OUT,exist_ok=True); mm=1/25.4
T=pd.read_csv(out('main_results.csv'))
name={'TF-IDF':'TF-IDF','TF-IDF + Forta/CRPWarner cascade':'Forta/CRPWarner cascade','TF-IDF + bytecode cascade':'Bytecode cascade','Bytecode n-gram':'Bytecode n-gram'}
conds=[('original','clean','Original source\nunmodified'),('original','obfuscated','Original source\nrenamed'),('nocommstr','clean','No comments/strings\nunmodified'),('nocommstr','obfuscated','No comments/strings\nrenamed')]
# Figure 3: MCC under the grouped split with bootstrap intervals
fig,ax=plt.subplots(figsize=(190*mm,62*mm)); models=['TF-IDF','Forta/CRPWarner cascade','Bytecode cascade','Bytecode n-gram']; off=np.linspace(-.27,.27,4)
for i,(v,c,lab) in enumerate(conds):
    for j,m in enumerate(models):
        r=T[(T.protocol=='grouped')&(T.model.map(name)==m)&(T.condition==c)&((T.variant==v)|((T.variant=='-')&(m=='Bytecode n-gram')))].iloc[0]
        ax.errorbar(i+off[j],r.MCC,yerr=[[r.MCC-r.MCC_lo],[r.MCC_hi-r.MCC]],fmt=MK[m],color=C[m],ms=5.5,mec='#222222' if m.startswith('Forta') else C[m],mew=.5,elinewidth=1,capsize=2,label=m if i==0 else None)
ax.set_xticks(range(4)); ax.set_xticklabels([l for *_,l in conds]); ax.set_ylabel('MCC (95% bootstrap interval)'); ax.set_ylim(.2,.72); ax.grid(axis='x',visible=False)
for x in (.5,1.5,2.5): ax.axvline(x,color='#cccccc',lw=.5)
ax.legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.13)); fig.tight_layout(); fig.savefig(OUT+'fig3_grouped_mcc.pdf'); plt.close()
# Figure 2: (a) contracts by near-duplicate group size, (b) AUC under the standard and the grouped split
gf_,grp=grouped_folds(); y=load()['y']; s=pd.Series(grp).value_counts()
fig,(a,b)=plt.subplots(1,2,figsize=(190*mm,60*mm),gridspec_kw={'width_ratios':[1,1.25]})
sizes=s.values; bins=[1,2,3,5,9,17,33]; lab=['1','2','3-4','5-8','9-16','17-27']; cnt=[((sizes>=bins[k])&(sizes<bins[k+1])).sum() for k in range(6)]; ctr=[sizes[(sizes>=bins[k])&(sizes<bins[k+1])].sum() for k in range(6)]
a.bar(range(6),ctr,color='#0072B2',width=.7); [a.text(k,ctr[k]+8,str(ctr[k]),ha='center',fontsize=6.5,color='#333333') for k in range(6)]
a.set_xticks(range(6)); a.set_xticklabels([f'{l}\n({c})' for l,c in zip(lab,cnt)]); a.set_ylim(0,600); a.set_xlabel('Group size in contracts (number of groups)'); a.set_ylabel('Contracts'); a.grid(axis='x',visible=False); a.set_title('(a)',loc='left',fontsize=8)
rows=[('TF-IDF, original source','original','TF-IDF + bytecode cascade','TF-IDF'),('TF-IDF, comments and strings only','comments+strings only',None,'TF-IDF'),('TF-IDF, no comments/strings','nocommstr',None,'TF-IDF'),('Bytecode n-gram','-',None,'Bytecode n-gram'),('Bytecode cascade, original source','original',None,'TF-IDF + bytecode cascade')]
for k,(lbl,v,_,m) in enumerate(rows):
    g=lambda p:T[(T.protocol==p)&(T.variant==v)&(T.condition=='clean')&(T.model==m)].AUC.iloc[0]
    st,gr=g('standard'),g('grouped'); b.plot([gr,st],[k,k],color='#bbbbbb',lw=1.2,zorder=1); b.scatter([st],[k],color='#0072B2',marker='o',s=22,zorder=2,label='Standard folds' if k==0 else None); b.scatter([gr],[k],color='#E69F00',marker='s',s=22,ec='#222222',lw=.5,zorder=2,label='Grouped folds' if k==0 else None)
b.set_yticks(range(len(rows))); b.set_yticklabels([r[0] for r in rows]); b.invert_yaxis(); b.set_xlabel('AUC on unmodified code'); b.legend(frameon=False,loc='lower right',bbox_to_anchor=(1.0,1.0),ncol=2,borderaxespad=0.1); b.grid(axis='y',visible=False); b.set_title('(b)',loc='left',fontsize=8)
fig.tight_layout(); fig.savefig(OUT+'fig2_duplicates.pdf'); plt.close()
# Figure 4: gain in MCC over the tuned CodeBERT for each seed
cb=pd.read_csv(out('codebert_per_seed.csv'))
fig,axs=plt.subplots(1,2,figsize=(190*mm,55*mm),sharey=True); rs=np.random.RandomState(1)
for ax,(c,t) in zip(axs,(('clean','(a) Unmodified code'),('obfuscated','(b) Renamed code'))):
    d=cb[(cb.variant=='original')&(cb.condition==c)].pivot_table(index='seed',columns='model',values='MCC')
    for k,(col,m) in enumerate((('cascade_forta','Forta/CRPWarner cascade'),('cascade_bytecode','Bytecode cascade'))):
        v=(d[col]-d.tuned).values; x=k+np.linspace(-.12,.12,len(v))
        ax.scatter(x,v,marker=MK[m],color=C[m],ec='#222222' if k==0 else C[m],lw=.5,s=26,zorder=3)
        ax.plot([k-.22,k+.22],[v.mean()]*2,color='#222222',lw=1.2,zorder=2)
    ax.axhline(0,color='#888888',lw=.8,ls='--'); ax.set_xticks([0,1]); ax.set_xticklabels(['with Forta/CRPWarner','with bytecode']); ax.set_xlim(-.6,1.6)
    ax.set_title(t,loc='left',fontsize=8); ax.grid(axis='x',visible=False)
axs[0].set_ylabel('MCC gain over tuned CodeBERT'); fig.tight_layout(); fig.savefig(OUT+'fig4_seed_stability.pdf'); plt.close()
# Figure 6: accuracy on the most confident share of contracts (standard split, original source)
D=load(); f=D['fold']; n=len(y); WB,WBi=bytecode_oof(D,f,'standard')
P1,P1i=oof(tfidf_src,{c:D['SRC']['original'][c] for c in ('clean','obfuscated')},y,f,('clean','obfuscated'))
fig,axs=plt.subplots(1,2,figsize=(190*mm,58*mm),sharey=True); cov=np.linspace(.2,1,81)
S={c:{} for c in ('clean','obfuscated')}
for c in S: S[c]={m:[np.zeros(n),np.zeros(n),np.zeros(n,bool)] for m in ('TF-IDF','Bytecode n-gram','Bytecode cascade')}
for k in range(5):
    tr,te=f!=k,f==k; kf=prune_flags(D['FLAGS']['clean'][tr],y[tr]); FL={c:D['FLAGS'][c][:,kf].any(1) for c in D['FLAGS']}
    th,g=tune(P1i[k][tr],WBi[k][tr],FL['clean'][tr],y[tr])
    for c in S:
        S[c]['TF-IDF'][0][te]=P1[c][te]; S[c]['TF-IDF'][1][te]=th; S[c]['Bytecode n-gram'][0][te]=WB[c][te]; S[c]['Bytecode n-gram'][1][te]=.5
        sc,_=EV.cascade(P1[c][te],WB[c][te],FL[c][te],*g); S[c]['Bytecode cascade'][0][te]=sc; S[c]['Bytecode cascade'][1][te]=g[-1]
for ax,(c,t) in zip(axs,(('clean','(a) Unmodified code'),('obfuscated','(b) Renamed code'))):
    for m,(s,th,_) in S[c].items():
        o=np.argsort(-np.abs(s-th),kind='stable'); pr=(s>=th); acc=[(pr[o[:int(round(q*n))]]==y[o[:int(round(q*n))]]).mean() for q in cov]
        ax.plot(cov*100,acc,color=C[m],lw=1.6,label=m,ls={'TF-IDF':'-','Bytecode n-gram':':','Bytecode cascade':'--'}[m])
    ax.set_xlabel('Coverage: share of contracts decided automatically (%)'); ax.set_title(t,loc='left',fontsize=8); ax.set_xlim(20,100); ax.invert_xaxis()
axs[0].set_ylabel('Accuracy on covered contracts'); axs[1].legend(frameon=False,loc='lower right'); fig.tight_layout(); fig.savefig(OUT+'fig6_operating_points.pdf'); plt.close()
# Figure 5: MCC on the 191 newest projects, temporal split against random folds
R=pd.read_csv(out('temporal_results.csv'))
mp=name
fig,ax=plt.subplots(figsize=(190*mm,60*mm)); 
for i,(v,c,lab) in enumerate(conds):
    for j,m in enumerate(models):
        sel=lambda sp:R[(R.split==sp)&(R.model.map(mp)==m)&(R.condition==c)&((R.variant==v)|(R.variant=='-'))].MCC.iloc[0]
        a_,t_=sel('random folds, same projects'),sel('temporal'); x=i+off[j]
        ax.plot([x,x],[t_,a_],color=C[m],lw=1,alpha=.6); ax.scatter([x],[a_],marker=MK[m],facecolor='white',edgecolor=C[m],s=22,lw=1,zorder=3); ax.scatter([x],[t_],marker=MK[m],color=C[m],ec='#222222' if m.startswith('Forta') else C[m],lw=.5,s=22,zorder=3,label=m if i==0 else None)
ax.set_xticks(range(4)); ax.set_xticklabels([l for *_,l in conds]); ax.set_ylabel('MCC, 191 newest projects'); ax.grid(axis='x',visible=False)
for x in (.5,1.5,2.5): ax.axvline(x,color='#cccccc',lw=.5)
h,l=ax.get_legend_handles_labels(); h+= [plt.Line2D([],[],marker='o',ls='',mfc='white',mec='#555555'),plt.Line2D([],[],marker='o',ls='',color='#555555')]; l+=['random folds (hollow)','temporal split (filled)']
ax.legend(h,l,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.24),fontsize=6.8,handletextpad=.3,columnspacing=1); fig.tight_layout(); fig.savefig(OUT+'fig5_temporal.pdf'); plt.close()
print('figures written to', OUT)
