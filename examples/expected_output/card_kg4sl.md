# SL benchmark audit card (slaudit 1.0.0)

Train rows 29,204; test rows 14,561.

## Flags

- **popularity** WARN: gene popularity explains 96% of the model's margin over chance
- **transductive** OK: 86% of test pairs have both genes seen in training (C1)
- **pair_overlap** OK: 0.0% of test pairs carry a training label
- **degree_preserving** INFO: popularity AUROC with degree-preserving negatives 0.549; report the model on the same negatives

## Popularity reference

AUROC 0.928 (95% CI 0.923-0.932); AUPR 0.945.

## Test composition

| class | meaning | n | share | popularity AUROC |
|---|---|---|---|---|
| C1 | both genes seen | 12,512 | 0.859 | 0.949 |
| C2 | one gene seen | 1,972 | 0.135 | 0.879 |
| C3 | no gene seen | 77 | 0.005 | 0.500 |

Test pairs that also carry a training label: 0 (0.0%).

## Degree-preserving negatives

7,169 negatives for 7,403 positives (unpaired stubs 468); popularity AUROC 0.549.
