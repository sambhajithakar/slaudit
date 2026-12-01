import sys,numpy as np,pandas as pd
src=open(__import__('os').path.join(__import__('os').path.dirname(__file__),'..','code','sase2.py')).read().split("sims = []")[0].replace("from sklearn.metrics import roc_auc_score","")
sys.argv=['x','.','.']; ns={}; exec(src,ns)
def gen(rs,G,K,sc):
    sd=0.12; rho={'rho0.2':0.2,'rho0.8':0.8}.get(sc,0.5)
    if sc=='t3':
        u=rs.standard_t(3,(1,G))/np.sqrt(3)*sd*np.sqrt(rho); e=rs.standard_t(3,(K,G))/np.sqrt(3)*sd*np.sqrt(1-rho)
    elif sc=='hetero':
        s=np.linspace(0.5,1.5,K)[:,None]
        u=rs.randn(1,G)*sd*np.sqrt(rho); e=rs.randn(K,G)*sd*np.sqrt(1-rho)*s
    elif sc=='block':  # configurations in 4 correlated blocks (near-copies), within-block rho .9
        u=rs.randn(1,G)*sd*np.sqrt(rho); bl=rs.randn(4,G)*sd*np.sqrt((1-rho)*0.8); e=bl[np.arange(K)%4]+rs.randn(K,G)*sd*np.sqrt((1-rho)*0.2)
    else:
        u=rs.randn(1,G)*sd*np.sqrt(rho); e=rs.randn(K,G)*sd*np.sqrt(1-rho)
    return u+e
rows=[]
for sc in ['rho0.2','rho0.8','t3','hetero','block']:
  for G in (8,20):
    for K in (32,377):
      rs=np.random.RandomState(123); cp=ct=cn=0; bp=[]; N=200
      for _ in range(N):
        D=gen(rs,G,K,sc)
        p=ns['sase_p'](D,800,rs=np.random.RandomState(rs.randint(1<<30))); t=ns['sase_t'](D,800,rs=np.random.RandomState(rs.randint(1<<30)))
        m,se=ns['nested'](D); cp+=p['certified']; ct+=t['certified']; cn+=(m-1.96*se>0); bp.append(p['sase'])
      r=dict(scenario=sc,G=G,K=K,nsim=N,cert_sase_p=cp/N,cert_sase_t=ct/N,cert_nested=cn/N,bias_sase_p=float(np.mean(bp)))
      rows.append(r); print(r,flush=True)
pd.DataFrame(rows).to_csv('sase_robustness_null.csv',index=False)
