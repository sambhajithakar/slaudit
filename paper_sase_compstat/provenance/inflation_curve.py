"""How much does choosing a scoring rule on the same screens inflate its apparent AUROC?
Builds the full combination x study AUROC matrix once, then measures, for candidate sets of
increasing size k, the gap between the score selected on training studies and what it achieves
on the held-out study."""
import numpy as np,pandas as pd,itertools,json
from scipy.stats import rankdata
d=np.load('all_features.npz',allow_pickle=True);F=d['F'].astype(np.float32);C=list(d['cols'])
for c in ['dep_mean_min','dep_line_both_viable']:
    F=np.hstack([F,-F[:,[C.index(c)]]]);C=C+['neg_'+c]
M=pd.read_csv('ext_meta.csv');M['screen']=M.study_origin.astype(str)+'_'+M.cell_line_origin.astype(str)
Q=np.empty_like(F)
for sc in M.screen.unique():
    m=(M.screen==sc).values;Q[m]=(rankdata(F[m],axis=0)-0.5)/m.sum()
def auroc(y,s):
    n1=y.sum();n0=len(y)-n1
    if n1==0 or n0==0: return np.nan
    r=rankdata(s);return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def within(y,s,g):
    num=den=0.
    for k in pd.unique(g):
        m=g==k;n1=y[m].sum();n0=m.sum()-n1
        if n1 and n0: num+=auroc(y[m],s[m])*n1*n0;den+=n1*n0
    return num/den if den else np.nan
ST=sorted(M.groupby('study_origin').y.sum()[lambda s:s>20].index.astype(str))
masks={st:(M.study_origin.astype(str)==st).values for st in ST}
cand=['pop_sum','pop_max','ppi_shared','ppi_min_size','bp_shared','pw_shared','cc_shared','emb_cos',
      'dep_sd_max','dep_sd_min','neg_dep_mean_min','dep_corr','neg_dep_line_both_viable']
idx={c:C.index(c) for c in cand}
COMB=[cb for r in (1,2,3) for cb in itertools.combinations(cand,r)]
A=np.zeros((len(COMB),len(ST)))
for a,cb in enumerate(COMB):
    s=Q[:,[idx[c] for c in cb]].mean(1)
    for b,st in enumerate(ST):
        m=masks[st];A[a,b]=within(M.y.values[m],s[m],M.screen.values[m])
np.savez('combo_matrix.npz',A=A,combos=np.array(['+'.join(c) for c in COMB]),studies=np.array(ST))
POP=[i for i,c in enumerate(COMB) if c==('pop_sum',)][0]
rng=np.random.default_rng(0)
rows=[]
for k in [1,2,5,10,25,50,100,200,len(COMB)]:
    for rep in range(200 if k<len(COMB) else 1):
        pick=rng.choice(len(COMB),min(k,len(COMB)),replace=False) if k<len(COMB) else np.arange(len(COMB))
        tr,re=[],[]
        for b in range(len(ST)):
            others=[x for x in range(len(ST)) if x!=b]
            med=np.median(A[np.ix_(pick,others)],axis=1)
            best=pick[int(np.argmax(med))]
            tr.append(med.max());re.append(A[best,b])
        rows.append(dict(k=k,rep=rep,train=float(np.mean(tr)),realised=float(np.mean(re)),
                         inflation=float(np.mean(tr)-np.mean(re)),
                         gain_vs_popularity=float(np.mean(re)-A[POP].mean())))
R=pd.DataFrame(rows);R.to_csv('inflation_curve.csv',index=False)
S=R.groupby('k')[['train','realised','inflation','gain_vs_popularity']].agg(['mean','std']).round(3)
print(S.to_string())
print('\npopularity baseline mean over studies:',round(A[POP].mean(),3))
