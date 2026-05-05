"""
Visualization module for Avellaneda-Stoikov market making replication.

Produces:
  - Representative path plots (mid-price, reservation price, bid, ask)
  - Terminal P&L histograms comparing inventory vs symmetric strategies
  - Sensitivity analysis plots (gamma vs metrics)
  - Appendix model diagnostics
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path


# Color scheme matching paper conventions
COLORS = {
    "mid": "black",
    "reservation": "blue",
    "bid": "green",
    "ask": "red",
    "inventory": "purple",
    "inventory_strategy": "#1f77b4",
    "symmetric_strategy": "#ff7f0e",
}


def plot_representative_path(
    path: dict,
    gamma: float,
    spread_mode: str,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot a representative market-making path.

    Shows mid-price, reservation price, bid quote, ask quote, and inventory.

    Parameters
    ----------
    path : dict
        Output from run_representative_path() with full state arrays.
    gamma : float
        Risk aversion (for title).
    spread_mode : str
        Spread convention label.
    save_path : Path, optional
        File path to save the figure.
    show : bool
        Whether to display the figure interactively.

    Returns
    -------
    plt.Figure
    """
    times = path["times"]
    S = path["S"]
    r = path["r"]
    bid = path["bid"]
    ask = path["ask"]
    q = path["q"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})

    ax1 = axes[0]
    ax1.plot(times, S, color=COLORS["mid"], lw=1.5, label="Mid-price $S_t$", zorder=3)
    ax1.plot(times, r, color=COLORS["reservation"], lw=1.5, ls="--",
             label="Reservation price $r_t$", zorder=3)
    ax1.plot(times, bid, color=COLORS["bid"], lw=1.0, ls="-.",
             label="Bid quote $p^b_t$", alpha=0.8)
    ax1.plot(times, ask, color=COLORS["ask"], lw=1.0, ls="-.",
             label="Ask quote $p^a_t$", alpha=0.8)
    ax1.set_ylabel("Price", fontsize=12)
    ax1.set_title(
        f"Representative Path — Inventory Strategy\n"
        f"$\\gamma={gamma}$, Spread: {spread_mode.replace('_', '-')}",
        fontsize=13,
    )
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.step(times, q, color=COLORS["inventory"], lw=1.5, where="post",
             label="Inventory $q_t$")
    ax2.axhline(0, color="gray", lw=0.8, ls="--")
    ax2.set_xlabel("Time $t$", fontsize=12)
    ax2.set_ylabel("Inventory $q_t$", fontsize=12)
    ax2.legend(loc="upper left", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_pnl_histograms(
    profits_inv: np.ndarray,
    profits_sym: np.ndarray,
    gamma: float,
    spread_mode: str,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot overlaid terminal P&L histograms for inventory vs symmetric strategies.

    Parameters
    ----------
    profits_inv : np.ndarray
        Terminal profits for inventory strategy.
    profits_sym : np.ndarray
        Terminal profits for symmetric strategy.
    gamma : float
        Risk aversion value.
    spread_mode : str
        Spread convention label.
    save_path : Path, optional
        File path to save.
    show : bool
        Display interactively.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    # Use common bin edges for fair comparison
    all_profits = np.concatenate([profits_inv, profits_sym])
    bins = np.linspace(np.percentile(all_profits, 0.5),
                       np.percentile(all_profits, 99.5), 50)

    ax.hist(profits_inv, bins=bins, alpha=0.6, color=COLORS["inventory_strategy"],
            label=f"Inventory (μ={np.mean(profits_inv):.2f}, σ={np.std(profits_inv):.2f})",
            density=True)
    ax.hist(profits_sym, bins=bins, alpha=0.6, color=COLORS["symmetric_strategy"],
            label=f"Symmetric (μ={np.mean(profits_sym):.2f}, σ={np.std(profits_sym):.2f})",
            density=True)

    ax.axvline(np.mean(profits_inv), color=COLORS["inventory_strategy"],
               lw=2, ls="--", alpha=0.9)
    ax.axvline(np.mean(profits_sym), color=COLORS["symmetric_strategy"],
               lw=2, ls="--", alpha=0.9)

    ax.set_xlabel("Terminal Profit $\\Pi_T$", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        f"Terminal P&L Distribution — $\\gamma={gamma}$\n"
        f"Spread: {spread_mode.replace('_', '-')}",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_sensitivity_curves(
    gamma_values: List[float],
    metrics_inv: List[Dict],
    metrics_sym: List[Dict],
    spread_mode: str,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot sensitivity of key metrics to gamma for both strategies.

    Parameters
    ----------
    gamma_values : list of float
        Gamma values tested.
    metrics_inv : list of dict
        Summary stats for inventory strategy per gamma.
    metrics_sym : list of dict
        Summary stats for symmetric strategy per gamma.
    spread_mode : str
        Spread convention label.
    save_path : Path, optional
        Save path.
    show : bool
        Display interactively.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Sensitivity to Risk Aversion $\\gamma$\n"
        f"Spread: {spread_mode.replace('_', '-')}",
        fontsize=14,
    )

    metric_keys = [
        ("Mean Profit", "Mean Profit $\\mathbb{E}[\\Pi_T]$"),
        ("Std Profit", "Std Profit $\\sigma(\\Pi_T)$"),
        ("Mean Final q", "Mean Final Inventory $\\mathbb{E}[q_T]$"),
        ("Std Final q", "Std Final Inventory $\\sigma(q_T)$"),
    ]

    for ax, (key, ylabel) in zip(axes.flat, metric_keys):
        inv_vals = [m[key] for m in metrics_inv]
        sym_vals = [m[key] for m in metrics_sym]

        ax.plot(gamma_values, inv_vals, "o-", color=COLORS["inventory_strategy"],
                label="Inventory", lw=2, ms=7)
        ax.plot(gamma_values, sym_vals, "s--", color=COLORS["symmetric_strategy"],
                label="Symmetric", lw=2, ms=7)
        ax.set_xlabel("$\\gamma$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xscale("log")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_multi_gamma_histograms(
    gamma_values: List[float],
    profits_inv_list: List[np.ndarray],
    profits_sym_list: List[np.ndarray],
    spread_mode: str,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot P&L histograms for multiple gamma values in a grid.

    Parameters
    ----------
    gamma_values : list of float
    profits_inv_list : list of np.ndarray
    profits_sym_list : list of np.ndarray
    spread_mode : str
    save_path : Path, optional
    show : bool

    Returns
    -------
    plt.Figure
    """
    n = len(gamma_values)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, gamma, p_inv, p_sym in zip(axes, gamma_values, profits_inv_list,
                                        profits_sym_list):
        all_p = np.concatenate([p_inv, p_sym])
        bins = np.linspace(np.percentile(all_p, 0.5),
                           np.percentile(all_p, 99.5), 50)

        ax.hist(p_inv, bins=bins, alpha=0.6, color=COLORS["inventory_strategy"],
                label=f"Inventory\nμ={np.mean(p_inv):.2f}, σ={np.std(p_inv):.2f}",
                density=True)
        ax.hist(p_sym, bins=bins, alpha=0.6, color=COLORS["symmetric_strategy"],
                label=f"Symmetric\nμ={np.mean(p_sym):.2f}, σ={np.std(p_sym):.2f}",
                density=True)
        ax.axvline(np.mean(p_inv), color=COLORS["inventory_strategy"], lw=2, ls="--")
        ax.axvline(np.mean(p_sym), color=COLORS["symmetric_strategy"], lw=2, ls="--")
        ax.set_title(f"$\\gamma = {gamma}$", fontsize=12)
        ax.set_xlabel("Terminal Profit $\\Pi_T$", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Terminal P&L Distributions — Spread: {spread_mode.replace('_', '-')}",
        fontsize=14,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_appendix_reservation_surface(
    gamma: float,
    sigma: float,
    T: float,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot the appendix model reservation price surface over (q, t).

    R^a(s,q,t) = s + ((1-2q)/2)*gamma*s^2*(exp(sigma^2*(T-t)) - 1)
    R^b(s,q,t) = s + ((-1-2q)/2)*gamma*s^2*(exp(sigma^2*(T-t)) - 1)

    Parameters
    ----------
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T : float
        Horizon.
    save_path : Path, optional
    show : bool

    Returns
    -------
    plt.Figure
    """
    s = 100.0
    q_vals = np.linspace(-5, 5, 50)
    t_vals = np.linspace(0, T * 0.99, 50)
    Q, Tv = np.meshgrid(q_vals, t_vals)
    T_minus_t = T - Tv

    adj = gamma * s ** 2 * (np.exp(sigma ** 2 * T_minus_t) - 1.0)
    R_a = s + ((1.0 - 2.0 * Q) / 2.0) * adj
    R_b = s + ((-1.0 - 2.0 * Q) / 2.0) * adj
    R_mid = (R_a + R_b) / 2.0  # midpoint of appendix reservation prices

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Appendix Model Reservation Prices — $\\gamma={gamma}$, $\\sigma={sigma}$",
        fontsize=13,
    )

    for ax, data, title in zip(
        axes,
        [R_a, R_b, R_mid],
        ["$R^a(s,q,t)$", "$R^b(s,q,t)$", "Midpoint $(R^a+R^b)/2$"],
    ):
        im = ax.contourf(q_vals, t_vals, data, levels=20, cmap="RdBu_r")
        plt.colorbar(im, ax=ax)
        ax.set_xlabel("Inventory $q$", fontsize=11)
        ax.set_ylabel("Time $t$", fontsize=11)
        ax.set_title(title, fontsize=12)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig
