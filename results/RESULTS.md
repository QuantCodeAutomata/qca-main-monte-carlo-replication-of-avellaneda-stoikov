# Avellaneda-Stoikov Market Making Replication — Results

## Experiment Parameters

| Parameter | Value |
|-----------|-------|
| S0 | 100.0 |
| T | 1.0 |
| sigma | 2.0 |
| dt | 0.005 |
| N | 200 |
| A | 140.0 |
| k | 1.5 |
| n_paths | 1000 |
| seed | 42 |
| gamma values | [0.01, 0.1, 0.5] |

---

## Experiment 1: Equation-Faithful Spread

Spread formula: `gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)`

| Strategy   | Spread            |   Mean Profit |   Std Profit |   Mean Final q |   Std Final q |   gamma |
|:-----------|:------------------|--------------:|-------------:|---------------:|--------------:|--------:|
| Inventory  | equation_faithful |         68.23 |         9.05 |           0.15 |          5.13 |    0.01 |
| Symmetric  | equation_faithful |         68.62 |        13    |           0.04 |          8.3  |    0.01 |
| Inventory  | equation_faithful |         64.62 |         6.6  |           0.12 |          2.9  |    0.1  |
| Symmetric  | equation_faithful |         67.36 |        12.93 |          -0.01 |          8.42 |    0.1  |
| Inventory  | equation_faithful |         48.53 |         5.97 |          -0.09 |          2.01 |    0.5  |
| Symmetric  | equation_faithful |         58.42 |        11.7  |          -0.22 |          6.99 |    0.5  |

**Key findings:**
- Inventory strategy shows lower Std(Profit) and Std(Final q) than symmetric
- Effect strengthens as gamma increases

---

## Experiment 2: Table-Faithful Spread

Spread formula: `(2/gamma)*ln(1 + gamma/k)` (constant in time)

**Paper target values:**
- gamma=0.1: Inventory (62.94, 5.89, 0.10, 2.80), Symmetric (67.21, 13.43, -0.018, 8.66)
- gamma=0.01: Inventory (66.78, 8.76, -0.02, 4.70), Symmetric (67.36, 13.40, -0.31, 8.65)
- gamma=0.5: Inventory (33.92, 4.72, -0.02, 1.88), Symmetric (66.20, 14.53, 0.25, 9.06)

| Strategy   | Spread         |   Mean Profit |   Std Profit |   Mean Final q |   Std Final q |   gamma |
|:-----------|:---------------|--------------:|-------------:|---------------:|--------------:|--------:|
| Inventory  | table_faithful |         68.46 |         8.89 |           0.07 |          5.21 |    0.01 |
| Symmetric  | table_faithful |         69.38 |        13.31 |           0.1  |          8.54 |    0.01 |
| Inventory  | table_faithful |         64.43 |         5.84 |          -0.21 |          2.96 |    0.1  |
| Symmetric  | table_faithful |         68.8  |        13.56 |          -0.53 |          8.8  |    0.1  |
| Inventory  | table_faithful |         23.73 |         4.83 |          -0    |          1.85 |    0.5  |
| Symmetric  | table_faithful |         67.91 |        12.84 |           0.56 |          8.78 |    0.5  |

**Key findings:**
- Table-faithful spread matches paper's reported spread values (~1.33, ~1.29, ~1.15)
- Inventory strategy substantially reduces P&L and inventory dispersion
- Mean profit sacrifice increases with gamma

---

## Experiment 3: Sensitivity Analysis to Gamma

Spread convention: table-faithful

| Strategy   | Spread         |   Mean Profit |   Std Profit |   Mean Final q |   Std Final q |   gamma |   spread |
|:-----------|:---------------|--------------:|-------------:|---------------:|--------------:|--------:|---------:|
| Inventory  | table_faithful |         68.5  |        12.36 |          -0.27 |          7.88 |   0.001 |   1.3329 |
| Symmetric  | table_faithful |         68.64 |        13.26 |          -0.12 |          9.16 |   0.001 |   1.3329 |
| Inventory  | table_faithful |         67.96 |         9.02 |          -0.04 |          5.43 |   0.01  |   1.3289 |
| Symmetric  | table_faithful |         68.93 |        13.49 |           0.3  |          8.79 |   0.01  |   1.3289 |
| Inventory  | table_faithful |         66.87 |         6.71 |           0    |          3.6  |   0.05  |   1.3116 |
| Symmetric  | table_faithful |         68.88 |        13.98 |           0.15 |          8.61 |   0.05  |   1.3116 |
| Inventory  | table_faithful |         64.18 |         6.16 |          -0.01 |          2.87 |   0.1   |   1.2908 |
| Symmetric  | table_faithful |         68.33 |        14.19 |           0.3  |          8.95 |   0.1   |   1.2908 |
| Inventory  | table_faithful |         57.36 |         5.34 |           0.15 |          2.4  |   0.2   |   1.2516 |
| Symmetric  | table_faithful |         68.81 |        13.72 |          -0.05 |          8.6  |   0.2   |   1.2516 |
| Inventory  | table_faithful |         23.71 |         4.99 |          -0.04 |          1.99 |   0.5   |   1.1507 |
| Symmetric  | table_faithful |         68.24 |        13.56 |          -0.04 |          8.87 |   0.5   |   1.1507 |
| Inventory  | table_faithful |        -42.56 |         8.42 |          -0.09 |          1.53 |   1     |   1.0217 |
| Symmetric  | table_faithful |         66.4  |        14.95 |           0.25 |          9.81 |   1     |   1.0217 |

**Key findings:**
- Clear risk-return frontier: higher gamma → lower profit, lower risk
- At very small gamma (0.001), inventory and symmetric strategies converge
- Inventory dispersion decreases monotonically with gamma

---

## Experiment 4: Path Diagnostics

**Sanity checks (reservation price direction):**

|   gamma | r_below_S_when_q_pos   | r_above_S_when_q_neg   | r_between_bid_ask   | all_passed   |
|--------:|:-----------------------|:-----------------------|:--------------------|:-------------|
|    0.1  | True                   | True                   | True                | True         |
|    0.01 | True                   | True                   | True                | True         |
|    0.1  | True                   | True                   | True                | True         |
|    0.5  | True                   | True                   | True                | True         |

**Key findings:**
- Representative paths confirm reservation price skews opposite to inventory
- KDE histograms show narrower P&L distributions under inventory control
- All sanity checks pass: r < S when q > 0, r > S when q < 0

---

## Experiment 5: Appendix Extension (GBM Model)

**NOTE:** This is an appendix extension, NOT part of the main reported tables.
Uses geometric Brownian motion and mean-variance objective.

| Strategy     | Spread           |   Mean Profit |   Std Profit |   Mean Final q |   Std Final q |   gamma |
|:-------------|:-----------------|--------------:|-------------:|---------------:|--------------:|--------:|
| Appendix-GBM | appendix_natural |          2.11 |         7.93 |           0.05 |          2.08 |    0.01 |
| Appendix-GBM | appendix_natural |          1.46 |         3.11 |           0.02 |          1.36 |    0.1  |
| Appendix-GBM | appendix_natural |          0.81 |         1.77 |          -0.06 |          1.09 |    0.5  |

**Key findings:**
- Appendix reservation prices show s^2 dependence (stronger than main model)
- Adjustment term decays to zero as t → T
- Qualitative inventory control behavior preserved under GBM dynamics

---

## Generated Figures

| File | Description |
|------|-------------|
| exp1_pnl_hist_gamma*.png | Exp 1 P&L histograms by gamma |
| exp1_path_gamma*.png | Exp 1 representative paths |
| exp1_multi_gamma_histograms.png | Exp 1 multi-gamma comparison |
| exp2_pnl_hist_gamma*.png | Exp 2 P&L histograms by gamma |
| exp2_path_gamma*.png | Exp 2 representative paths |
| exp2_multi_gamma_histograms.png | Exp 2 multi-gamma comparison |
| exp3_sensitivity_curves.png | Exp 3 sensitivity curves |
| exp3_spread_and_frontier.png | Exp 3 risk-return frontier |
| exp4_representative_path_gamma*.png | Exp 4 representative paths |
| exp4_kde_hist_gamma*.png | Exp 4 KDE histograms |
| exp5_appendix_surface_gamma*.png | Exp 5 reservation price surfaces |
| exp5_appendix_path_gamma*.png | Exp 5 GBM paths |
| exp5_appendix_summary.png | Exp 5 summary plots |
