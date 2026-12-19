"""Selection-only reference growth of Section 6.2 (Online Resource 1, Table S5 note).
Expected maximum of K null configurations, each the mean over G = 8 experiments of a shared experiment
effect plus an independent error (between-experiment SD 0.12, correlation 0.5), for K = 2 ... 1,885.
Extracted verbatim from the growth() step of the archived analysis script (41_Manuscript_v5/code/sase.py,
RandomState(0), first use of the generator), so it reproduces data/supplement/sase_theory_growth.csv.
Usage: python theory_growth.py OUT.csv"""
import sys
import numpy as np, pandas as pd

rng = np.random.RandomState(0)


def growth(K_list, G=8, sd=0.12, rho=0.5, reps=400):
    rows = []
    for K in K_list:
        mx = []
        for _ in range(reps):
            u = rng.randn(1, G) * sd * np.sqrt(rho)
            e = rng.randn(K, G) * sd * np.sqrt(1 - rho)
            mx.append((u + e).mean(1).max())
        rows.append({"K": K, "log2K": np.log2(K), "E_max": np.mean(mx)})
    df = pd.DataFrame(rows)
    sl, ic = np.polyfit(df.log2K, df.E_max, 1)
    return df, float(sl), float(ic)


if __name__ == '__main__':
    df, slope, icpt = growth([2, 4, 8, 16, 32, 64, 128, 256, 377, 512, 1024, 1885])
    df.to_csv(sys.argv[1], index=False)
    print(f"E[max] grows {slope:.4f} AUROC per doubling (intercept {icpt:.4f})")
