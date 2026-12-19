"""Fetch TCGA clinical data from the GDC API for several disease cohorts.

Cluster = tissue source site (the contributing institution).
"""
import json, urllib.request, time

GROUPS = {
    "lung":       ["TCGA-LUAD", "TCGA-LUSC"],
    "breast":     ["TCGA-BRCA"],
    "headneck":   ["TCGA-HNSC"],
    "kidney":     ["TCGA-KIRC", "TCGA-KIRP"],
    "colorectal": ["TCGA-COAD", "TCGA-READ"],
    "stomach":    ["TCGA-STAD"],
    "glioma":     ["TCGA-LGG", "TCGA-GBM"],
    "ovary":      ["TCGA-OV"],
    "bladder":    ["TCGA-BLCA"],
    "liver":      ["TCGA-LIHC"],
}
FIELDS = ",".join([
    "submitter_id", "project.project_id",
    "tissue_source_site.code", "tissue_source_site.name",
    "demographic.sex_at_birth", "demographic.race", "demographic.vital_status",
    "demographic.days_to_death", "demographic.age_at_index",
    "diagnoses.ajcc_pathologic_stage", "diagnoses.ajcc_pathologic_t",
    "diagnoses.ajcc_pathologic_n", "diagnoses.ajcc_pathologic_m",
    "diagnoses.days_to_last_follow_up", "diagnoses.primary_diagnosis",
    "diagnoses.prior_malignancy", "diagnoses.tumor_grade",
    "exposures.pack_years_smoked", "exposures.cigarettes_per_day",
])


def fetch(projects):
    body = json.dumps({
        "filters": {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
        "fields": FIELDS, "format": "JSON", "size": "5000"}).encode()
    req = urllib.request.Request("https://api.gdc.cancer.gov/cases", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["data"]["hits"]


if __name__ == "__main__":
    out = {}
    for g, pr in GROUPS.items():
        for attempt in range(3):
            try:
                h = fetch(pr)
                out[g] = h
                print(g, len(h), flush=True)
                break
            except Exception as e:
                print(g, "retry", e, flush=True); time.sleep(5)
    json.dump(out, open("tcga_clinical.json", "w"))
    print("total", sum(len(v) for v in out.values()))
