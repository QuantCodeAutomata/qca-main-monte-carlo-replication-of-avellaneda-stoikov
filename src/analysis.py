"""
Analysis and aggregation utilities for Avellaneda-Stoikov replication.

Provides summary statistics, comparison tables, and diagnostic metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


def summary_stats(profits: np.ndarray, final_qs: np.ndarray,
                  strategy_label: str, spread_label: str) -> Dict:
    """
    Compute summary statistics for a Monte Carlo run.

    Parameters
    ----------
    profits : np.ndarray
        Terminal profits from all paths.
    final_qs : np.ndarray
        Terminal inventories from all paths.
    strategy_label : str
        Human-readable strategy name.
    spread_label : str
        Spread convention label.

    Returns
    -------
    dict
        Summary statistics dictionary.
    """
    return {
        "Strategy": strategy_label,
        "Spread": spread_label,
        "Mean Profit": round(float(np.mean(profits)), 2),
        "Std Profit": round(float(np.std(profits)), 2),
        "Mean Final q": round(float(np.mean(final_qs)), 2),
        "Std Final q": round(float(np.std(final_qs)), 2),
    }


def build_results_table(
    results: List[Dict],
    gamma: float,
) -> pd.DataFrame:
    """
    Build a formatted results table for a given gamma.

    Parameters
    ----------
    results : list of dict
        List of summary stat dicts from summary_stats().
    gamma : float
        Risk aversion value (for display).

    Returns
    -------
    pd.DataFrame
        Formatted results table.
    """
    df = pd.DataFrame(results)
    df.index = range(len(df))
    return df


def compute_path_diagnostics(
    q_paths: np.ndarray,
    r_paths: np.ndarray,
    S_paths: np.ndarray,
) -> Dict:
    """
    Compute pathwise diagnostic metrics for sensitivity analysis.

    Parameters
    ----------
    q_paths : np.ndarray, shape (n_paths, N+1)
        Inventory paths.
    r_paths : np.ndarray, shape (n_paths, N+1)
        Reservation price paths.
    S_paths : np.ndarray, shape (n_paths, N+1)
        Mid-price paths.

    Returns
    -------
    dict
        Diagnostic metrics.
    """
    avg_abs_q = float(np.mean(np.abs(q_paths)))
    avg_skew = float(np.mean(r_paths - S_paths))
    return {
        "avg_abs_inventory": round(avg_abs_q, 4),
        "avg_quote_skew": round(avg_skew, 4),
    }


def compute_spread_values(
    gamma_values: List[float],
    sigma: float,
    k: float,
) -> pd.DataFrame:
    """
    Compute spread values for each gamma under both conventions.

    Parameters
    ----------
    gamma_values : list of float
        Risk aversion values.
    sigma : float
        Volatility.
    k : float
        Intensity decay.

    Returns
    -------
    pd.DataFrame
        Spread values by gamma and convention.
    """
    rows = []
    for g in gamma_values:
        liquidity = (2.0 / g) * np.log(1.0 + g / k)
        eq_faithful_t0 = g * sigma ** 2 * 1.0 + liquidity  # at t=0, T-t=1
        rows.append({
            "gamma": g,
            "table_faithful_spread": round(liquidity, 4),
            "equation_faithful_spread_t0": round(eq_faithful_t0, 4),
        })
    return pd.DataFrame(rows)
