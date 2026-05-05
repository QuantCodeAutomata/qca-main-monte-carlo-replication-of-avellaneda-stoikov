"""
Experiment 3: Sensitivity analysis to risk aversion gamma in
Avellaneda-Stoikov finite-horizon market making.

Uses table-faithful spread convention (constant in time).
Sweeps gamma over {0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import SimConfig
from src.simulator import run_monte_carlo, simulate_path
from src.analysis import summary_stats
from src.plots import plot_sensitivity_curves


RESULTS_DIR = Path(__file__).parent.parent / "results"
# Fixed spread convention for this experiment
SPREAD_MODE = "table_faithful"

# Extended gamma grid (includes required {0.01, 0.1, 0.5} plus extras)
GAMMA_GRID = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]


def run_exp_3(config: SimConfig = None, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Run Experiment 3: sensitivity analysis to gamma.

    Parameters
    ----------
    config : SimConfig, optional
        Simulation configuration.
    results_dir : Path
        Directory to save results.

    Returns
    -------
    pd.DataFrame
        Sensitivity results table.
    """
    if config is None:
        config = SimConfig()

    results_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    metrics_inv = []
    metrics_sym = []

    print("=" * 65)
    print("Experiment 3: Sensitivity Analysis to Risk Aversion gamma")
    print("=" * 65)
    print(f"Spread mode: {SPREAD_MODE}")
    print(f"Gamma grid: {GAMMA_GRID}")
    print(f"N paths: {config.n_paths}")
    print()

    for gamma in GAMMA_GRID:
        seed_inv = config.seed + int(gamma * 10000) + 2
        seed_sym = config.seed + int(gamma * 10000) + 12000

        profits_inv, qs_inv = run_monte_carlo(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="reservation",
            n_paths=config.n_paths, S0=config.S0, T=config.T,
            sigma=config.sigma, dt=config.dt, N=config.N,
            q0=config.q0, X0=config.X0, A=config.A, k=config.k,
            seed=seed_inv,
        )
        profits_sym, qs_sym = run_monte_carlo(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="mid",
            n_paths=config.n_paths, S0=config.S0, T=config.T,
            sigma=config.sigma, dt=config.dt, N=config.N,
            q0=config.q0, X0=config.X0, A=config.A, k=config.k,
            seed=seed_sym,
        )

        # Compute spread value for this gamma
        spread_val = (2.0 / gamma) * np.log(1.0 + gamma / config.k)

        stats_inv = summary_stats(profits_inv, qs_inv, "Inventory", SPREAD_MODE)
        stats_sym = summary_stats(profits_sym, qs_sym, "Symmetric", SPREAD_MODE)
        stats_inv["gamma"] = gamma
        stats_sym["gamma"] = gamma
        stats_inv["spread"] = round(spread_val, 4)
        stats_sym["spread"] = round(spread_val, 4)

        metrics_inv.append(stats_inv)
        metrics_sym.append(stats_sym)
        all_rows.extend([stats_inv, stats_sym])

        print(f"gamma={gamma:.3f}: "
              f"Inv Profit={stats_inv['Mean Profit']:.2f}±{stats_inv['Std Profit']:.2f}, "
              f"Inv q_std={stats_inv['Std Final q']:.2f} | "
              f"Sym Profit={stats_sym['Mean Profit']:.2f}±{stats_sym['Std Profit']:.2f}, "
              f"Sym q_std={stats_sym['Std Final q']:.2f}")

    # Sensitivity curves plot
    sens_path = results_dir / "exp3_sensitivity_curves.png"
    plot_sensitivity_curves(
        GAMMA_GRID, metrics_inv, metrics_sym, SPREAD_MODE,
        save_path=sens_path,
    )
    print(f"\nSaved sensitivity curves: {sens_path.name}")

    # Additional diagnostic: spread vs gamma
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Spread and Fill Diagnostics vs $\\gamma$\n"
        f"Spread: {SPREAD_MODE.replace('_', '-')}",
        fontsize=13,
    )

    spreads = [(2.0 / g) * np.log(1.0 + g / config.k) for g in GAMMA_GRID]
    axes[0].semilogx(GAMMA_GRID, spreads, "o-", color="navy", lw=2, ms=7)
    axes[0].set_xlabel("$\\gamma$", fontsize=12)
    axes[0].set_ylabel("Spread", fontsize=12)
    axes[0].set_title("Spread vs $\\gamma$ (table-faithful)", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # Risk-return frontier
    std_profits_inv = [m["Std Profit"] for m in metrics_inv]
    mean_profits_inv = [m["Mean Profit"] for m in metrics_inv]
    std_profits_sym = [m["Std Profit"] for m in metrics_sym]
    mean_profits_sym = [m["Mean Profit"] for m in metrics_sym]

    axes[1].plot(std_profits_inv, mean_profits_inv, "o-",
                 color="#1f77b4", lw=2, ms=7, label="Inventory")
    axes[1].plot(std_profits_sym, mean_profits_sym, "s--",
                 color="#ff7f0e", lw=2, ms=7, label="Symmetric")
    for i, g in enumerate(GAMMA_GRID):
        axes[1].annotate(f"γ={g}", (std_profits_inv[i], mean_profits_inv[i]),
                         textcoords="offset points", xytext=(5, 3), fontsize=7)
    axes[1].set_xlabel("Std(Profit)", fontsize=12)
    axes[1].set_ylabel("Mean Profit", fontsize=12)
    axes[1].set_title("Risk-Return Frontier", fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    diag_path = results_dir / "exp3_spread_and_frontier.png"
    fig.savefig(diag_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostics: {diag_path.name}")

    df = pd.DataFrame(all_rows)
    csv_path = results_dir / "exp3_sensitivity_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path.name}")

    return df


if __name__ == "__main__":
    df = run_exp_3()
    print("\nSensitivity Results:")
    print(df.to_string(index=False))
