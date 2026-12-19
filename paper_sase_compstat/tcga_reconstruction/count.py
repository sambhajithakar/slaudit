import json,sys,numpy as np,pandas as pd
fu=json.load(open('fu.json'))
def mk(variant):
    s={}
    for g,hits in fu.items():
        for h in hits:
            dem=h.get('demographic') or {}; sid=h['submitter_id']
            vs=dem.get('vital_status'); dd=dem.get('days_to_death')
            a=[x.get('days_to_follow_up') for x in (h.get('follow_ups') or []) if x.get('days_to_follow_up') is not None]
            b=[x.get('days_to_last_follow_up') for x in (h.get('diagnoses') or []) if x.get('days_to_last_follow_up') is not None]
            c = a+b if variant in ('both','both_deadany') else (a if variant=='fu' else b)
            if vs=='Dead' and dd is not None: s[sid]=[float(dd),False]
            elif variant=='both_deadany' and dd is not None: s[sid]=[float(dd),False]
            elif c: s[sid]=[float(max(c)),True]
    return s
for v in ['diag','fu','both','both_deadany']:
    json.dump(mk(v),open('tcga_survival.json','w'))
    src=open('tcga_sase.py').read().split('def auroc_or_nan')[0]
    ns={}; exec(src.replace('from clinical_sase import MODELS, IMPUT, pipe  # reuse the same family',''),ns)
    raw=json.load(open('tcga_clinical.json')); res=[]; alld=[]
    for name,hits in raw.items():
        d=ns['build'](hits); d['cohort']=name; alld.append(d)
        c=d.groupby('site').agg(n=('y','size'),pos=('y','sum')); k=c[(c.n>=15)&(c.pos>=3)&(c.n-c.pos>=3)]
        if len(k)>=6: res.append(f"{name}:{int(k.n.sum())}/{len(k)}")
    P=pd.concat(alld); c=P.groupby('site').agg(n=('y','size'),pos=('y','sum')); k=c[(c.n>=25)&(c.pos>=3)&(c.n-c.pos>=3)]
    res.append(f"pan:{int(k.n.sum())}/{len(k)}")
    print(v,' '.join(res))
