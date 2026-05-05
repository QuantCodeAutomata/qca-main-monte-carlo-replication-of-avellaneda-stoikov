"""
Experiment 2: Monte Carlo replication of Avellaneda-Stoikov finite-horizon
market making using the table-faithful spread.

Spread formula: (2/gamma)*ln(1 + gamma/k)  [constant in time]

Target table values (from paper):
  gamma=0.1:  Inventory (62.94, 5.89, 0.10, 2.80), Symmetric (67.21, 13.43, -0.018, 8.66)
  gamma=0.01: Inventory (66.78, 8.76, -0.02, 4.70), Symmetric (67.36, 13.40, -0.31, 8.65)
  gamma=0.5:  Inventory (33.92, 4.72, -0.02, 1.88), Symmetric (66.20, 14.53, 0.25, 9.06)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import SimConfig
from src.simulator import run_monte_carlo, run_representative_path
from src.analysis import summary_stats, compute_spread_values
from src.plots import (
    plot_representative_path,
    plot_pnl_histograms,
    plot_multi_gamma_histograms,
)


RESULTS_DIR = Path(__file__).parent.parent / "results"
SPREAD_MODE = "table_faithful"

# Paper's target values for comparison
PAPER_TARGETS = {
    0.01: {
        "inventory": {"mean_profit": 66.78, "std_profit": 8.76,
                      "mean_q": -0.02, "std_q": 4.70},
        "symmetric": {"mean_profit": 67.36, "std_profit": 13.40,
                      "mean_q": -0.31, "std_q": 8.65},
    },
    0.1: {
        "inventory": {"mean_profit": 62.94, "std_profit": 5.89,
                      "mean_q": 0.10, "std_q": 2.80},
        "symmetric": {"mean_profit": 67.21, "std_profit": 13.43,
                      "mean_q": -0.018, "std_q": 8.66},
    },
    0.5: {
        "inventory": {"mean_profit": 33.92, "std_profit": 4.72,
                      "mean_q": -0.02, "std_q": 1.88},
        "symmetric": {"mean_profit": 66.20, "std_profit": 14.53,
                      "mean_q": 0.25, "std_q": 9.06},
    },
}


def run_exp_2(config: SimConfig = None, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Run Experiment 2: table-faithful spread Monte Carlo comparison.

    Parameters
    ----------
    config : SimConfig, optional
        Simulation configuration.
    results_dir : Path
        Directory to save results.

    Returns
    -------
    pd.DataFrame
        Combined results table.
    """
    if config is None:
        config = SimConfig()

    results_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    print("=" * 65)
    print("Experiment 2: Table-Faithful Spread Monte Carlo")
    print("=" * 65)
    print(f"Spread mode: {SPREAD_MODE}")
    print(f"Spread formula: (2/gamma)*ln(1 + gamma/k)  [constant in time]")
    print(f"N paths: {config.n_paths}, N steps: {config.N}")
    print()

    # Show spread values
    spread_df = compute_spread_values(config.gamma_values, config.sigma, config.k)
    print("Spread values by gamma:")
    print(spread_df.to_string(index=False))
    print()

    for gamma in config.gamma_values:
        print(f"--- gamma = {gamma} ---")

        # Inventory strategy
        seed_inv = config.seed + int(gamma * 1000) + 1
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

        # Symmetric benchmark
        seed_sym = config.seed + int(gamma * 1000) + 10001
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

        stats_inv = summary_stats(profits_inv, qs_inv, "Inventory", SPREAD_MODE)
        stats_sym = summary_stats(profits_sym, qs_sym, "Symmetric", SPREAD_MODE)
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

        # Compare to paper targets if available
        if gamma in PAPER_TARGETS:
            tgt_inv = PAPER_TARGETS[gamma]["inventory"]
            tgt_sym = PAPER_TARGETS[gamma]["symmetric"]
            print(f"  Paper target (Inventory): "
                  f"Profit={tgt_inv['mean_profit']:.2f} "
                  f"± {tgt_inv['std_profit']:.2f}, "
                  f"q={tgt_inv['mean_q']:.3f} "
                  f"± {tgt_inv['std_q']:.2f}")
            print(f"  Paper target (Symmetric): "
                  f"Profit={tgt_sym['mean_profit']:.2f} "
                  f"± {tgt_sym['std_profit']:.2f}, "
                  f"q={tgt_sym['mean_q']:.3f} "
                  f"± {tgt_sym['std_q']:.2f}")

        # P&L histogram
        hist_path = results_dir / f"exp2_pnl_hist_gamma{gamma}.png"
        plot_pnl_histograms(
            profits_inv, profits_sym, gamma, SPREAD_MODE,
            save_path=hist_path,
        )
        print(f"  Saved histogram: {hist_path.name}")

        # Representative path
        path_seed = config.seed + int(gamma * 1000) + 20001
        rep_path = run_representative_path(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="reservation",
            S0=config.S0, T=config.T, sigma=config.sigma,
            dt=config.dt, N=config.N, q0=config.q0, X0=config.X0,
            A=config.A, k=config.k, seed=path_seed,
        )
        path_fig_path = results_dir / f"exp2_path_gamma{gamma}.png"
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
        seed_inv = config.seed + int(gamma * 1000) + 1
        seed_sym = config.seed + int(gamma * 1000) + 10001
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

    multi_hist_path = results_dir / "exp2_multi_gamma_histograms.png"
    plot_multi_gamma_histograms(
        gamma_vals, p_inv_list, p_sym_list, SPREAD_MODE,
        save_path=multi_hist_path,
    )
    print(f"Saved multi-gamma histogram: {multi_hist_path.name}")

    df = pd.DataFrame(all_results)
    csv_path = results_dir / "exp2_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path.name}")

    return df


if __name__ == "__main__":
    df = run_exp_2()
    print("\nFull Results Table:")
    print(df.to_string(index=False))
