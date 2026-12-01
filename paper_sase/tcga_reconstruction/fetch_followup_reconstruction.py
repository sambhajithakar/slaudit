import json,urllib.request
G={"lung":["TCGA-LUAD","TCGA-LUSC"],"breast":["TCGA-BRCA"],"headneck":["TCGA-HNSC"],"kidney":["TCGA-KIRC","TCGA-KIRP"],"colorectal":["TCGA-COAD","TCGA-READ"],"stomach":["TCGA-STAD"],"glioma":["TCGA-LGG","TCGA-GBM"],"ovary":["TCGA-OV"],"bladder":["TCGA-BLCA"],"liver":["TCGA-LIHC"]}
F="submitter_id,demographic.vital_status,demographic.days_to_death,follow_ups.days_to_follow_up,diagnoses.days_to_last_follow_up"
out={}
for g,p in G.items():
    body=json.dumps({"filters":{"op":"in","content":{"field":"cases.project.project_id","value":p}},"fields":F,"format":"JSON","size":"5000"}).encode()
    r=urllib.request.urlopen(urllib.request.Request("https://api.gdc.cancer.gov/cases",data=body,headers={"Content-Type":"application/json"}),timeout=120)
    out[g]=json.load(r)["data"]["hits"]; print(g,len(out[g]),flush=True)
json.dump(out,open('fu.json','w'))
