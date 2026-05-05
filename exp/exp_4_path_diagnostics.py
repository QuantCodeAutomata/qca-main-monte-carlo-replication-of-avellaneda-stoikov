"""
Experiment 4: Representative path and distributional diagnostics for
Avellaneda-Stoikov market making.

Produces:
  - Representative path plots (S_t, r_t, bid, ask, q_t)
  - Terminal P&L histograms with KDE overlays
  - Sanity checks: reservation price direction, quote bracketing

Uses table-faithful spread convention.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import SimConfig
from src.simulator import run_monte_carlo, run_representative_path
from src.analysis import summary_stats
from src.plots import plot_representative_path, plot_pnl_histograms


RESULTS_DIR = Path(__file__).parent.parent / "results"
SPREAD_MODE = "table_faithful"
# Default gamma for representative path
DEFAULT_GAMMA = 0.1


def select_representative_path(
    gamma: float,
    config: SimConfig,
    n_candidates: int = 50,
) -> dict:
    """
    Select a representative path closest to the median terminal profit.

    Simulates n_candidates paths and returns the one with terminal profit
    closest to the median, avoiding cherry-picking.

    Parameters
    ----------
    gamma : float
        Risk aversion.
    config : SimConfig
        Simulation parameters.
    n_candidates : int
        Number of candidate paths to evaluate.

    Returns
    -------
    dict
        Full path state arrays for the selected path.
    """
    rng = np.random.default_rng(config.seed + int(gamma * 1000) + 30000)

    # First pass: collect terminal profits
    terminal_profits = []
    for i in range(n_candidates):
        path = run_representative_path(
            gamma=gamma, spread_mode=SPREAD_MODE, center_mode="reservation",
            S0=config.S0, T=config.T, sigma=config.sigma,
            dt=config.dt, N=config.N, q0=config.q0, X0=config.X0,
            A=config.A, k=config.k,
            seed=config.seed + int(gamma * 1000) + 30000 + i,
        )
        terminal_profits.append(path["profit"])

    median_profit = np.median(terminal_profits)
    best_idx = int(np.argmin(np.abs(np.array(terminal_profits) - median_profit)))

    # Return the selected path
    return run_representative_path(
        gamma=gamma, spread_mode=SPREAD_MODE, center_mode="reservation",
        S0=config.S0, T=config.T, sigma=config.sigma,
        dt=config.dt, N=config.N, q0=config.q0, X0=config.X0,
        A=config.A, k=config.k,
        seed=config.seed + int(gamma * 1000) + 30000 + best_idx,
    )


def validate_path_sanity(path: dict, gamma: float) -> dict:
    """
    Validate sanity conditions on a representative path.

    Checks:
      1. When q > 0, reservation price r < S (below mid)
      2. When q < 0, reservation price r > S (above mid)
      3. Bid < reservation price < Ask

    Parameters
    ----------
    path : dict
        Full path arrays.
    gamma : float
        Risk aversion (for reporting).

    Returns
    -------
    dict
        Validation results.
    """
    S = path["S"]
    r = path["r"]
    bid = path["bid"]
    ask = path["ask"]
    q = path["q"]

    # Check 1: r < S when q > 0
    mask_pos = q > 0
    check1 = bool(np.all(r[mask_pos] <= S[mask_pos])) if mask_pos.any() else True

    # Check 2: r > S when q < 0
    mask_neg = q < 0
    check2 = bool(np.all(r[mask_neg] >= S[mask_neg])) if mask_neg.any() else True

    # Check 3: bid <= r <= ask
    check3 = bool(np.all(bid <= r + 1e-10) and np.all(r <= ask + 1e-10))

    return {
        "gamma": gamma,
        "r_below_S_when_q_pos": check1,
        "r_above_S_when_q_neg": check2,
        "r_between_bid_ask": check3,
        "all_passed": check1 and check2 and check3,
    }


def plot_pnl_with_kde(
    profits_inv: np.ndarray,
    profits_sym: np.ndarray,
    gamma: float,
    save_path: Path,
) -> None:
    """
    Plot terminal P&L histograms with KDE overlays.

    Parameters
    ----------
    profits_inv : np.ndarray
        Inventory strategy profits.
    profits_sym : np.ndarray
        Symmetric strategy profits.
    gamma : float
        Risk aversion.
    save_path : Path
        Output file path.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    all_p = np.concatenate([profits_inv, profits_sym])
    bins = np.linspace(np.percentile(all_p, 0.5), np.percentile(all_p, 99.5), 50)

    ax.hist(profits_inv, bins=bins, alpha=0.4, color="#1f77b4",
            label="Inventory", density=True)
    ax.hist(profits_sym, bins=bins, alpha=0.4, color="#ff7f0e",
            label="Symmetric", density=True)

    # KDE overlays
    x_range = np.linspace(bins[0], bins[-1], 300)
    kde_inv = gaussian_kde(profits_inv)
    kde_sym = gaussian_kde(profits_sym)
    ax.plot(x_range, kde_inv(x_range), color="#1f77b4", lw=2.5,
            label=f"Inventory KDE (μ={np.mean(profits_inv):.2f}, σ={np.std(profits_inv):.2f})")
    ax.plot(x_range, kde_sym(x_range), color="#ff7f0e", lw=2.5,
            label=f"Symmetric KDE (μ={np.mean(profits_sym):.2f}, σ={np.std(profits_sym):.2f})")

    ax.axvline(np.mean(profits_inv), color="#1f77b4", lw=1.5, ls="--", alpha=0.8)
    ax.axvline(np.mean(profits_sym), color="#ff7f0e", lw=1.5, ls="--", alpha=0.8)

    ax.set_xlabel("Terminal Profit $\\Pi_T = X_T + q_T S_T$", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        f"Terminal P&L Distribution with KDE — $\\gamma={gamma}$\n"
        f"Spread: {SPREAD_MODE.replace('_', '-')}",
        fontsize=13,
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_exp_4(config: SimConfig = None, results_dir: Path = RESULTS_DIR) -> dict:
    """
    Run Experiment 4: path diagnostics and distributional analysis.

    Parameters
    ----------
    config : SimConfig, optional
        Simulation configuration.
    results_dir : Path
        Directory to save results.

    Returns
    -------
    dict
        Validation results and summary statistics.
    """
    if config is None:
        config = SimConfig()

    results_dir.mkdir(parents=True, exist_ok=True)
    validation_results = []
    all_stats = []

    print("=" * 65)
    print("Experiment 4: Path Diagnostics and Distributional Analysis")
    print("=" * 65)
    print(f"Spread mode: {SPREAD_MODE}")
    print(f"Representative path gamma: {DEFAULT_GAMMA}")
    print()

    # --- Representative path for default gamma ---
    print(f"Generating representative path (gamma={DEFAULT_GAMMA})...")
    rep_path = select_representative_path(DEFAULT_GAMMA, config)
    val = validate_path_sanity(rep_path, DEFAULT_GAMMA)
    validation_results.append(val)

    print(f"  Path sanity checks: {val}")

    path_fig = results_dir / f"exp4_representative_path_gamma{DEFAULT_GAMMA}.png"
    plot_representative_path(
        rep_path, DEFAULT_GAMMA, SPREAD_MODE, save_path=path_fig,
    )
    print(f"  Saved: {path_fig.name}")

    # --- All gamma values: paths + histograms ---
    for gamma in config.gamma_values:
        print(f"\n--- gamma = {gamma} ---")

        # Representative path
        rep = select_representative_path(gamma, config)
        val = validate_path_sanity(rep, gamma)
        validation_results.append(val)
        print(f"  Sanity checks: {val}")

        path_fig = results_dir / f"exp4_path_gamma{gamma}.png"
        plot_representative_path(rep, gamma, SPREAD_MODE, save_path=path_fig)
        print(f"  Saved path: {path_fig.name}")

        # Monte Carlo for histograms
        seed_inv = config.seed + int(gamma * 1000) + 3
        seed_sym = config.seed + int(gamma * 1000) + 13000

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

        stats_inv = summary_stats(profits_inv, qs_inv, "Inventory", SPREAD_MODE)
        stats_sym = summary_stats(profits_sym, qs_sym, "Symmetric", SPREAD_MODE)
        stats_inv["gamma"] = gamma
        stats_sym["gamma"] = gamma
        all_stats.extend([stats_inv, stats_sym])

        print(f"  Inventory: Profit={stats_inv['Mean Profit']:.2f}±{stats_inv['Std Profit']:.2f}")
        print(f"  Symmetric: Profit={stats_sym['Mean Profit']:.2f}±{stats_sym['Std Profit']:.2f}")

        # KDE histogram
        kde_path = results_dir / f"exp4_kde_hist_gamma{gamma}.png"
        plot_pnl_with_kde(profits_inv, profits_sym, gamma, kde_path)
        print(f"  Saved KDE histogram: {kde_path.name}")

    # Save validation results
    val_df = pd.DataFrame(validation_results)
    val_csv = results_dir / "exp4_validation.csv"
    val_df.to_csv(val_csv, index=False)
    print(f"\nSaved validation results: {val_csv.name}")

    stats_df = pd.DataFrame(all_stats)
    stats_csv = results_dir / "exp4_stats.csv"
    stats_df.to_csv(stats_csv, index=False)
    print(f"Saved stats: {stats_csv.name}")

    return {"validation": validation_results, "stats": all_stats}


if __name__ == "__main__":
    results = run_exp_4()
    print("\nValidation Summary:")
    for v in results["validation"]:
        print(f"  gamma={v['gamma']}: all_passed={v['all_passed']}")
