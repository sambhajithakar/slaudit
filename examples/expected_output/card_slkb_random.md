# SL benchmark audit card (slaudit 1.0.0)

Train rows 224,226; test rows 56,257.

## Flags

- **popularity** INFO: popularity reference AUROC 0.794 (no model score given)
- **transductive** WARN: 100% of test pairs have both genes seen in training (C1)
- **pair_overlap** WARN: 65.9% of test pairs carry a training label
- **degree_preserving** INFO: popularity AUROC with degree-preserving negatives 0.573; report the model on the same negatives
- **resolution** FAIL: G = 3 independent components; smallest attainable two-sided p = 0.25 (needs G >= 6 for alpha = 0.05)

## Popularity reference

AUROC 0.794 (95% CI 0.784-0.804); AUPR 0.471.
Label-frequency reference (uses measured negatives): AUROC 0.932; AUPR 0.639.

## Test composition

| class | meaning | n | share | popularity AUROC |
|---|---|---|---|---|
| C1 | both genes seen | 56,199 | 0.999 | 0.795 |
| C2 | one gene seen | 6 | 0.000 | nan |
| C3 | no gene seen | 52 | 0.001 | 0.500 |

Test pairs that also carry a training label: 37,088 (65.9%).

## Degree-preserving negatives

2,542 negatives for 2,785 positives (unpaired stubs 486); popularity AUROC 0.573.

## Resolution limit

33 contexts, 11 studies, 22 cell models form G = 3 independent components. Smallest attainable p: one-sided 0.125, two-sided 0.25.
