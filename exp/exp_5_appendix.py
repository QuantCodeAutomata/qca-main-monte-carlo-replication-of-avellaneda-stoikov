"""
Experiment 5: Appendix extension — alternative reservation prices under
geometric Brownian motion and mean-variance objective.

IMPORTANT: This is an appendix extension, NOT part of the main reported
Monte Carlo tables. Results should NOT be compared numerically to the
main experiment tables.

Implements:
  - Appendix reservation prices R^a and R^b
  - GBM price dynamics (exact lognormal discretization)
  - Pathway A: Reservation price surface diagnostics
  - Pathway B: Optional execution simulation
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
from src.appendix_model import (
    appendix_reservation_ask,
    appendix_reservation_bid,
    appendix_reservation_midpoint,
    run_appendix_monte_carlo,
    compute_reservation_price_grid,
    simulate_appendix_path,
)
from src.plots import plot_appendix_reservation_surface
from src.analysis import summary_stats


RESULTS_DIR = Path(__file__).parent.parent / "results"


def run_pathway_a_diagnostics(
    gamma: float,
    sigma: float,
    T: float,
    results_dir: Path,
) -> None:
    """
    Pathway A: Reservation price surface diagnostics.

    Verifies:
      1. When q > 0, midpoint reservation price < S (discourages accumulation)
      2. As t -> T, adjustment term -> 0
      3. Dependence on s^2 (stronger than main model's linear-in-S dependence)

    Parameters
    ----------
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T : float
        Horizon.
    results_dir : Path
        Output directory.
    """
    print(f"\n  Pathway A: Reservation price diagnostics (gamma={gamma})")

    # Surface plot
    surf_path = results_dir / f"exp5_appendix_surface_gamma{gamma}.png"
    plot_appendix_reservation_surface(gamma, sigma, T, save_path=surf_path)
    print(f"    Saved surface plot: {surf_path.name}")

    # Verify monotonic behavior at fixed s=100
    s = 100.0
    q_test = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    t_test = np.array([0.0, 0.25, 0.5, 0.75, 0.99])

    print(f"    Reservation price midpoint at s={s}, t=0:")
    for q in q_test:
        r_mid = appendix_reservation_midpoint(s, q, gamma, sigma, T)
        print(f"      q={q:+.0f}: R_mid={r_mid:.4f}, R_mid - S={r_mid - s:.4f}")

    print(f"    Time decay of adjustment term (q=1):")
    for t in t_test:
        T_minus_t = T - t
        adj = gamma * s ** 2 * (np.exp(sigma ** 2 * T_minus_t) - 1.0)
        r_mid = appendix_reservation_midpoint(s, 1.0, gamma, sigma, T_minus_t)
        print(f"      t={t:.2f}: adj={adj:.4f}, R_mid={r_mid:.4f}")

    # Verify s^2 dependence
    s_vals = np.array([50.0, 100.0, 150.0, 200.0])
    print(f"    s^2 dependence (q=1, t=0):")
    for sv in s_vals:
        adj = gamma * sv ** 2 * (np.exp(sigma ** 2 * T) - 1.0)
        r_mid = appendix_reservation_midpoint(sv, 1.0, gamma, sigma, T)
        print(f"      s={sv:.0f}: adj={adj:.4f}, R_mid - s={r_mid - sv:.4f}")


def run_pathway_b_simulation(
    gamma: float,
    config: SimConfig,
    results_dir: Path,
) -> dict:
    """
    Pathway B: Execution simulation with appendix reservation prices.

    NOTE: This is an extension. The appendix does not fully specify the
    same closed-form spread optimization as the main model. The spread
    here is the natural spread R^a - R^b from the appendix formulas.

    Parameters
    ----------
    gamma : float
        Risk aversion.
    config : SimConfig
        Simulation parameters.
    results_dir : Path
        Output directory.

    Returns
    -------
    dict
        Summary statistics.
    """
    print(f"\n  Pathway B: Execution simulation (gamma={gamma})")

    profits, final_qs = run_appendix_monte_carlo(
        gamma=gamma,
        sigma=config.sigma,
        T=config.T,
        dt=config.dt,
        N=config.N,
        S0=config.S0,
        q0=config.q0,
        X0=config.X0,
        A=config.A,
        k=config.k,
        n_paths=config.n_paths,
        seed=config.seed + int(gamma * 1000) + 50000,
    )

    stats = summary_stats(profits, final_qs, "Appendix-GBM", "appendix_natural")
    stats["gamma"] = gamma
    print(f"    Profit: {stats['Mean Profit']:.2f} ± {stats['Std Profit']:.2f}")
    print(f"    Final q: {stats['Mean Final q']:.2f} ± {stats['Std Final q']:.2f}")

    # Representative path
    rng = np.random.default_rng(config.seed + int(gamma * 1000) + 60000)
    rep = simulate_appendix_path(
        gamma=gamma, sigma=config.sigma, T=config.T, dt=config.dt,
        N=config.N, S0=config.S0, q0=config.q0, X0=config.X0,
        A=config.A, k=config.k, rng=rng, store_path=True,
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(
        f"Appendix Extension — GBM Path\n"
        f"$\\gamma={gamma}$, Spread: natural (R^a - R^b)",
        fontsize=13,
    )

    ax1 = axes[0]
    ax1.plot(rep["times"], rep["S"], color="black", lw=1.5, label="Mid-price $S_t$")
    ax1.plot(rep["times"], rep["R_a"], color="red", lw=1.0, ls="-.",
             label="Ask reservation $R^a_t$", alpha=0.8)
    ax1.plot(rep["times"], rep["R_b"], color="green", lw=1.0, ls="-.",
             label="Bid reservation $R^b_t$", alpha=0.8)
    ax1.set_ylabel("Price", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.step(rep["times"], rep["q"], color="purple", lw=1.5, where="post",
             label="Inventory $q_t$")
    ax2.axhline(0, color="gray", lw=0.8, ls="--")
    ax2.set_xlabel("Time $t$", fontsize=12)
    ax2.set_ylabel("Inventory $q_t$", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path_fig = results_dir / f"exp5_appendix_path_gamma{gamma}.png"
    fig.savefig(path_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved path: {path_fig.name}")

    return stats


def run_exp_5(config: SimConfig = None, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Run Experiment 5: appendix GBM model extension.

    Parameters
    ----------
    config : SimConfig, optional
        Simulation configuration.
    results_dir : Path
        Directory to save results.

    Returns
    -------
    pd.DataFrame
        Summary statistics from Pathway B simulation.
    """
    if config is None:
        config = SimConfig()

    results_dir.mkdir(parents=True, exist_ok=True)
    all_stats = []

    print("=" * 65)
    print("Experiment 5: Appendix Extension — GBM Model")
    print("=" * 65)
    print("NOTE: This is an appendix extension, NOT part of the main tables.")
    print(f"Gamma values: {config.gamma_values}")
    print()

    for gamma in config.gamma_values:
        print(f"=== gamma = {gamma} ===")

        # Pathway A: diagnostics
        run_pathway_a_diagnostics(gamma, config.sigma, config.T, results_dir)

        # Pathway B: simulation
        stats = run_pathway_b_simulation(gamma, config, results_dir)
        all_stats.append(stats)

    # Summary comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Appendix Extension — GBM Model Summary", fontsize=13)

    gammas = [s["gamma"] for s in all_stats]
    mean_profits = [s["Mean Profit"] for s in all_stats]
    std_profits = [s["Std Profit"] for s in all_stats]
    std_qs = [s["Std Final q"] for s in all_stats]

    axes[0].plot(gammas, mean_profits, "o-", color="navy", lw=2, ms=8)
    axes[0].set_xlabel("$\\gamma$", fontsize=12)
    axes[0].set_ylabel("Mean Terminal Profit", fontsize=12)
    axes[0].set_title("Mean Profit vs $\\gamma$ (Appendix GBM)", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(gammas, std_qs, "s-", color="darkred", lw=2, ms=8)
    axes[1].set_xlabel("$\\gamma$", fontsize=12)
    axes[1].set_ylabel("Std(Final Inventory)", fontsize=12)
    axes[1].set_title("Inventory Dispersion vs $\\gamma$ (Appendix GBM)", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    summary_fig = results_dir / "exp5_appendix_summary.png"
    fig.savefig(summary_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved summary: {summary_fig.name}")

    df = pd.DataFrame(all_stats)
    csv_path = results_dir / "exp5_appendix_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path.name}")

    return df


if __name__ == "__main__":
    df = run_exp_5()
    print("\nAppendix Results:")
    print(df.to_string(index=False))
