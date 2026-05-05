# Avellaneda-Stoikov Market Making Replication

A complete Python replication of the Avellaneda-Stoikov (2008) finite-horizon market-making model, including Monte Carlo simulations, sensitivity analysis, path diagnostics, and an appendix GBM extension.

## Overview

This repository implements the core Monte Carlo experiments from:

> Avellaneda, M., & Stoikov, S. (2008). *High-frequency trading in a limit order book*. Quantitative Finance, 8(3), 217–224.

### Key Features

- **Inventory-based quoting strategy** using the finite-horizon reservation price
- **Symmetric benchmark** centered at mid-price with the same spread
- **Two spread conventions**: equation-faithful and table-faithful
- **Sensitivity analysis** across risk aversion parameter γ
- **Appendix extension**: GBM price dynamics with mean-variance objective

## Repository Structure

```
repo/
├── data/                    # Synthetic data only (no external data required)
├── src/
│   ├── config.py            # Simulation parameters
│   ├── simulator.py         # Core Monte Carlo engine
│   ├── analysis.py          # Aggregation and metrics
│   ├── plots.py             # Visualization
│   └── appendix_model.py    # Appendix GBM extension
├── exp/
│   ├── exp_1_equation_faithful.py   # Exp 1: equation-faithful spread
│   ├── exp_2_table_faithful.py      # Exp 2: table-faithful spread
│   ├── exp_3_sensitivity.py         # Exp 3: gamma sensitivity
│   ├── exp_4_path_diagnostics.py    # Exp 4: path visualization
│   └── exp_5_appendix.py            # Exp 5: GBM appendix
├── tests/
│   └── test_simulator.py    # pytest tests
├── results/
│   └── RESULTS.md           # Summary of findings
├── main.py                  # Run all experiments
└── README.md
```

## Model Description

### Reservation Price
```
r(S, q, t) = S - q * γ * σ² * (T - t)
```

### Spread Conventions

**Equation-faithful** (finite-horizon):
```
spread(t) = γ * σ² * (T - t) + (2/γ) * ln(1 + γ/k)
```

**Table-faithful** (constant, matches paper's reported table values):
```
spread = (2/γ) * ln(1 + γ/k)
```

### Fill Intensity
```
λ(δ) = A * exp(-k * δ)
```

### Mid-Price Dynamics (Binomial Brownian)
```
S_{t+dt} = S_t ± σ * √(dt)  with equal probability
```

### Terminal Profit
```
Π_T = X_T + q_T * S_T
```

## Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| S₀ | 100 | Initial mid-price |
| T | 1 | Horizon |
| σ | 2 | Volatility |
| dt | 0.005 | Time step |
| N | 200 | Number of steps |
| A | 140 | Intensity scale |
| k | 1.5 | Intensity decay |
| γ | {0.01, 0.1, 0.5} | Risk aversion |
| n_paths | 1000 | Monte Carlo paths |

## Installation

```bash
pip install numpy pandas matplotlib seaborn scipy
```

## Usage

### Run all experiments
```bash
python main.py
```

### Run individual experiments
```bash
python exp/exp_1_equation_faithful.py
python exp/exp_2_table_faithful.py
python exp/exp_3_sensitivity.py
python exp/exp_4_path_diagnostics.py
python exp/exp_5_appendix.py
```

### Run tests
```bash
pytest tests/ -v
```

## Results

See [results/RESULTS.md](results/RESULTS.md) for detailed findings.

### Key Findings

1. **Inventory control reduces risk**: The inventory-based strategy consistently shows lower P&L standard deviation and lower terminal inventory dispersion than the symmetric benchmark.

2. **Risk-return trade-off**: Higher γ → stronger inventory control → lower profit variance but lower mean profit.

3. **Convergence at small γ**: At γ = 0.01, the two strategies produce similar outcomes, confirming the theoretical limit.

4. **Spread convention matters**: The table-faithful spread best reproduces the paper's reported numerical values.

## Experiments

| Exp | Description | Spread |
|-----|-------------|--------|
| 1 | Main MC comparison | Equation-faithful |
| 2 | Main MC comparison | Table-faithful (matches paper tables) |
| 3 | Sensitivity to γ | Table-faithful |
| 4 | Path diagnostics & histograms | Table-faithful |
| 5 | Appendix GBM extension | Natural (R^a - R^b) |

## References

Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
