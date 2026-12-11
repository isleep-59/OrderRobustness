# Course project results: deit_tiny_patch16_224, Q=2000

Baseline seed 42; patch_size=16; Problem A K=16.

## Table 1: Main Solver Comparison

| Solver | Problem A Mean Max Margin | Problem A Fooling Rate (%) | Problem A Avg Time (s) | Problem A Wilcoxon p (vs SA / vs Memetic GA) | Problem B Fooling Rate (%) | Problem B Median k* (IQR) | Problem B %(k* <= 6) | Problem B %(k* <= 8) | Problem B Avg Time (s) | Problem B Full-Capped Wilcoxon p (vs SA / vs Memetic GA) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Budgeted Random | -1.048 | 35.000 | 0.884 | 0.0000 / 0.0000 | 76.000 | 76 (7–165) | 24.000 | 25.000 | 0.780 | 0.0000 / 0.0000 |
| Hill Climbing | 1.290 | 66.000 | 16.336 | 0.0187 / 0.9233 | 98.000 | 12 (4–22) | 41.000 | 45.000 | 16.613 | 0.0058 / 0.0000 |
| SA | 1.443 | 68.000 | 16.852 | — / 0.0333 | 98.000 | 10 (4–20) | 42.000 | 46.000 | 16.486 | — / 0.0000 |
| PMX Repair GA | 0.666 | 60.000 | 1.064 | 0.0000 / 0.0000 | 98.000 | 96 (50–132) | 7.000 | 8.000 | 1.045 | 0.0000 / 0.0000 |
| Sparse GA | 1.055 | 66.000 | 1.451 | 0.0000 / 0.0001 | 90.000 | 11 (4–33) | 41.000 | 45.000 | 1.558 | 0.0000 / 0.0379 |
| Sparse Memetic GA | 1.309 | 67.000 | 1.459 | 0.0333 / — | 93.000 | 11 (3–29) | 42.000 | 44.000 | 2.314 | 0.0000 / — |

k* quantiles and percentages use the full sample denominator; ∞ denotes censored quantiles. IQR is shown as the 25th–75th percentile interval. Wilcoxon tests are paired and two-sided; Problem B full-capped tests replace failures with (image_size // patch_size)² + 1.

## Table 2: Operator Ablation

| Solver | Problem A Mean Max Margin | Problem A Fooling Rate (%) | Problem A Avg Time (s) | Problem A Wilcoxon p (vs SA / vs Memetic GA) | Problem B Fooling Rate (%) | Problem B Median k* (IQR) | Problem B %(k* <= 6) | Problem B %(k* <= 8) | Problem B Avg Time (s) | Problem B Full-Capped Wilcoxon p (vs SA / vs Memetic GA) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PMX Repair GA | 0.666 | 60.000 | 1.064 | 0.0000 / 0.0000 | 98.000 | 96 (50–132) | 7.000 | 8.000 | 1.045 | 0.0000 / 0.0000 |
| Sparse GA | 1.055 | 66.000 | 1.451 | 0.0000 / 0.0001 | 90.000 | 11 (4–33) | 41.000 | 45.000 | 1.558 | 0.0000 / 0.0379 |
| Sparse Memetic GA | 1.309 | 67.000 | 1.459 | 0.0333 / — | 93.000 | 11 (3–29) | 42.000 | 44.000 | 2.314 | 0.0000 / — |
| Hill Climbing | 1.290 | 66.000 | 16.336 | 0.0187 / 0.9233 | 98.000 | 12 (4–22) | 41.000 | 45.000 | 16.613 | 0.0058 / 0.0000 |
| SA | 1.443 | 68.000 | 16.852 | — / 0.0333 | 98.000 | 10 (4–20) | 42.000 | 46.000 | 16.486 | — / 0.0000 |

## Multi-seed Mean ± Std

Each seed has equal weight; standard deviations use ddof=0.

- SA, Problem A, seeds [42, 43, 44]: mean margin 1.456 ± 0.028; fooling rate 68.333 ± 0.471%; mean time 17.324 s.

- Sparse Memetic GA, Problem A, seeds [42, 43, 44]: mean margin 1.314 ± 0.015; fooling rate 66.333 ± 0.471%; mean time 1.552 s.
