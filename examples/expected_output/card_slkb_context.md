# SL benchmark audit card (slaudit 1.0.0)

Train rows 276,708; test rows 3,775.

## Flags

- **popularity** INFO: popularity reference AUROC 0.657 (no model score given)
- **transductive** OK: 52% of test pairs have both genes seen in training (C1)
- **pair_overlap** WARN: 2.3% of test pairs carry a training label
- **degree_preserving** INFO: popularity AUROC with degree-preserving negatives 0.511; report the model on the same negatives
- **resolution** FAIL: G = 3 independent components; smallest attainable two-sided p = 0.25 (needs G >= 6 for alpha = 0.05)

## Popularity reference

AUROC 0.657 (95% CI 0.602-0.708); AUPR 0.051.
Label-frequency reference (uses measured negatives): AUROC 0.519; AUPR 0.029.

## Test composition

| class | meaning | n | share | popularity AUROC |
|---|---|---|---|---|
| C1 | both genes seen | 1,962 | 0.520 | 0.682 |
| C2 | one gene seen | 1,540 | 0.408 | 0.583 |
| C3 | no gene seen | 273 | 0.072 | 0.500 |

Test pairs that also carry a training label: 86 (2.3%).

## Degree-preserving negatives

98 negatives for 102 positives (unpaired stubs 8); popularity AUROC 0.511.

## Resolution limit

33 contexts, 11 studies, 22 cell models form G = 3 independent components. Smallest attainable p: one-sided 0.125, two-sided 0.25.
