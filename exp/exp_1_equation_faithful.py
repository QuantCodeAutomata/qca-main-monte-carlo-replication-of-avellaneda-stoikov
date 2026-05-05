"""
Experiment 1: Monte Carlo replication of Avellaneda-Stoikov finite-horizon
market making using the equation-faithful spread.

Spread formula: gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)

Compares inventory-based strategy vs symmetric benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import SimConfig
from src.simulator import run_monte_carlo, run_representative_path
from src.analysis import summary_stats, build_results_table
from src.plots import (
    plot_representative_path,
    plot_pnl_histograms,
    plot_multi_gamma_histograms,
)


RESULTS_DIR = Path(__file__).parent.parent / "results"
SPREAD_MODE = "equation_faithful"


def run_exp_1(config: SimConfig = None, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Run Experiment 1: equation-faithful spread Monte Carlo comparison.

    Parameters
    ----------
    config : SimConfig, optional
        Simulation configuration. Uses defaults if None.
    results_dir : Path
        Directory to save results.

    Returns
    -------
    pd.DataFrame
        Combined results table across all gamma values.
    """
    if config is None:
        config = SimConfig()

    results_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    print("=" * 65)
    print("Experiment 1: Equation-Faithful Spread Monte Carlo")
    print("=" * 65)
    print(f"Spread mode: {SPREAD_MODE}")
    print(f"Spread formula: gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)")
    print(f"N paths: {config.n_paths}, N steps: {config.N}")
    print()

    for gamma in config.gamma_values:
        print(f"--- gamma = {gamma} ---")

        # Inventory strategy
        seed_inv = config.seed + int(gamma * 1000)
        profits_inv, qs_inv = run_monte_carlo(
            gamma=gamma,
            spread_mode=SPREAD_MODE,
            center_mode="reservation",
            n_paths=config.n_paths,
            S0=config.S0, T=config.T, sigma=config.sigma,
            dt=config.dt, N=config.N, q0=config.q0, X0=config.X0,
            A=config.A, k=config.k,
            seed=seed_inv,
        )

        # Symmetric benchmark (same spread, centered at mid)
        seed_sym = config.seed + int(gamma * 1000) + 10000
        profits_sym, qs_sym = run_monte_carlo(
            gamma=gamma,
            spread_mode=SPREAD_MODE,
            center_mode="mid",
            n_paths=config.n_paths,
            S0=config.S0, T=config.T, sigma=config.sigma,
            dt=config.dt, N=config.N, q0=config.q0, X0=config.X0,
            A=config.A, k=config.k,
            seed=seed_sym,
        )

        stats_inv = summary_stats(profits_inv, qs_inv,
                                   "Inventory", SPREAD_MODE)
        stats_sym = summary_stats(profits_sym, qs_sym,
                                   "Symmetric", SPREAD_MODE)
        stats_inv["gamma"] = gamma
        stats_sym["gamma"] = gamma

        all_results.extend([stats_inv, stats_sym])

        print(f"  Inventory : Profit={stats_inv['Mean Profit']:.2f} "
              f"± {stats_inv['Std Profit']:.2f}, "
              f"q={stats_inv['Mean Final q']:.2f} "
              f"± {stats_inv['Std Final q']:.2f}")
        print(f"  Symmetric : Profit={stats_sym['Mean Profit']:.2f} "
              f"± {stats_sym['Std Profit']:.2f}, "
              f"q={stats_sym['Mean Final q']:.2f} "
              f"± {stats_sym['Std Final q']:.2f}")

        # P&L histogram
        hist_path = results_dir / f"exp1_pnl_hist_gamma{gamma}.png"
        plot_pnl_histograms(
            profits_inv, profits_sym, gamma, SPREAD_MODE,
            save_path=hist_path,
        )
        print(f"  Saved histogram: {hist_path.name}")

        # Representative path (inventory strategy)
        path_seed = config.seed + int(gamma * 1000) + 20000
        rep_path = run_representative_path(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="reservation",
            S0=config.S0, T=config.T, sigma=config.sigma,
            dt=config.dt, N=config.N, q0=config.q0, X0=config.X0,
            A=config.A, k=config.k, seed=path_seed,
        )
        path_fig_path = results_dir / f"exp1_path_gamma{gamma}.png"
        plot_representative_path(
            rep_path, gamma, SPREAD_MODE, save_path=path_fig_path,
        )
        print(f"  Saved path plot: {path_fig_path.name}")
        print()

    # Multi-gamma histogram
    gamma_vals = config.gamma_values
    p_inv_list = []
    p_sym_list = []
    for gamma in gamma_vals:
        seed_inv = config.seed + int(gamma * 1000)
        seed_sym = config.seed + int(gamma * 1000) + 10000
        pi, qi = run_monte_carlo(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="reservation",
            n_paths=config.n_paths, S0=config.S0, T=config.T,
            sigma=config.sigma, dt=config.dt, N=config.N,
            q0=config.q0, X0=config.X0, A=config.A, k=config.k,
            seed=seed_inv,
        )
        ps, qs = run_monte_carlo(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="mid",
            n_paths=config.n_paths, S0=config.S0, T=config.T,
            sigma=config.sigma, dt=config.dt, N=config.N,
            q0=config.q0, X0=config.X0, A=config.A, k=config.k,
            seed=seed_sym,
        )
        p_inv_list.append(pi)
        p_sym_list.append(ps)

    multi_hist_path = results_dir / "exp1_multi_gamma_histograms.png"
    plot_multi_gamma_histograms(
        gamma_vals, p_inv_list, p_sym_list, SPREAD_MODE,
        save_path=multi_hist_path,
    )
    print(f"Saved multi-gamma histogram: {multi_hist_path.name}")

    df = pd.DataFrame(all_results)
    csv_path = results_dir / "exp1_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path.name}")

    return df


if __name__ == "__main__":
    df = run_exp_1()
    print("\nFull Results Table:")
    print(df.to_string(index=False))
