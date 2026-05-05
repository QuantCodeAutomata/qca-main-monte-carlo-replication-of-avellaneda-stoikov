"""
Appendix model: Avellaneda-Stoikov alternative reservation prices under
geometric Brownian motion and mean-variance objective.

Custom implementation — Context7 found no library equivalent.
This is an extension of the main model, NOT part of the reported tables.

Objective: V(x,s,q,t) = E_t[(x + q*S_T) - (gamma/2)*(q*S_T - q*s)^2]

Reservation prices (from paper appendix):
  R^a(s,q,t) = s + ((1-2q)/2) * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)
  R^b(s,q,t) = s + ((-1-2q)/2) * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)

GBM discretization (exact lognormal):
  S_{t+dt} = S_t * exp(-0.5*sigma^2*dt + sigma*sqrt(dt)*Z_t)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict


def appendix_reservation_ask(
    s: float, q: float, gamma: float, sigma: float, T_minus_t: float
) -> float:
    """
    Compute appendix ask reservation price.

    R^a(s,q,t) = s + ((1-2q)/2) * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)

    Parameters
    ----------
    s : float
        Current stock price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T_minus_t : float
        Remaining time.

    Returns
    -------
    float
        Ask reservation price.
    """
    adj = gamma * s ** 2 * (np.exp(sigma ** 2 * T_minus_t) - 1.0)
    return s + ((1.0 - 2.0 * q) / 2.0) * adj


def appendix_reservation_bid(
    s: float, q: float, gamma: float, sigma: float, T_minus_t: float
) -> float:
    """
    Compute appendix bid reservation price.

    R^b(s,q,t) = s + ((-1-2q)/2) * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)

    Parameters
    ----------
    s : float
        Current stock price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T_minus_t : float
        Remaining time.

    Returns
    -------
    float
        Bid reservation price.
    """
    adj = gamma * s ** 2 * (np.exp(sigma ** 2 * T_minus_t) - 1.0)
    return s + ((-1.0 - 2.0 * q) / 2.0) * adj


def appendix_reservation_midpoint(
    s: float, q: float, gamma: float, sigma: float, T_minus_t: float
) -> float:
    """
    Compute midpoint of appendix reservation prices.

    Midpoint = (R^a + R^b) / 2 = s - q * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)

    Parameters
    ----------
    s : float
        Current stock price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T_minus_t : float
        Remaining time.

    Returns
    -------
    float
        Midpoint reservation price.
    """
    adj = gamma * s ** 2 * (np.exp(sigma ** 2 * T_minus_t) - 1.0)
    return s - q * adj


def simulate_gbm_path(
    S0: float,
    sigma: float,
    T: float,
    dt: float,
    N: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulate a geometric Brownian motion path using exact lognormal increments.

    S_{t+dt} = S_t * exp(-0.5*sigma^2*dt + sigma*sqrt(dt)*Z_t)

    Parameters
    ----------
    S0 : float
        Initial stock price.
    sigma : float
        Volatility.
    T : float
        Horizon.
    dt : float
        Time step.
    N : int
        Number of steps.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray, shape (N+1,)
        Stock price path.
    """
    Z = rng.standard_normal(N)
    log_increments = (-0.5 * sigma ** 2 * dt) + sigma * np.sqrt(dt) * Z
    S = np.empty(N + 1)
    S[0] = S0
    for i in range(N):
        S[i + 1] = S[i] * np.exp(log_increments[i])
    return S


def simulate_appendix_path(
    gamma: float,
    sigma: float,
    T: float,
    dt: float,
    N: int,
    S0: float,
    q0: int,
    X0: float,
    A: float,
    k: float,
    rng: np.random.Generator,
    store_path: bool = False,
) -> dict:
    """
    Simulate one path of the appendix model with GBM price dynamics.

    Uses appendix reservation prices R^a and R^b directly as quotes.
    Spread is implicitly defined as R^a - R^b.

    NOTE: This is an extension — the appendix does not fully specify
    the same closed-form spread optimization as the main model.
    The spread here is the natural spread from R^a - R^b.

    Parameters
    ----------
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T : float
        Horizon.
    dt : float
        Time step.
    N : int
        Number of steps.
    S0 : float
        Initial stock price.
    q0 : int
        Initial inventory.
    X0 : float
        Initial cash.
    A : float
        Intensity scale.
    k : float
        Intensity decay.
    rng : np.random.Generator
        Random number generator.
    store_path : bool
        Store full path arrays.

    Returns
    -------
    dict
        Terminal profit, final inventory, and optionally path arrays.
    """
    S = float(S0)
    q = float(q0)
    X = float(X0)

    if store_path:
        times = np.empty(N + 1)
        S_arr = np.empty(N + 1)
        R_a_arr = np.empty(N + 1)
        R_b_arr = np.empty(N + 1)
        q_arr = np.empty(N + 1, dtype=float)
        times[0] = 0.0
        S_arr[0] = S
        q_arr[0] = q

    # Pre-draw random numbers
    Z = rng.standard_normal(N)
    u_ask = rng.uniform(0.0, 1.0, size=N)
    u_bid = rng.uniform(0.0, 1.0, size=N)

    for i in range(N):
        t = i * dt
        T_minus_t = T - t

        # Appendix reservation prices
        R_a = appendix_reservation_ask(S, q, gamma, sigma, T_minus_t)
        R_b = appendix_reservation_bid(S, q, gamma, sigma, T_minus_t)

        # Quote distances from mid-price
        delta_ask = R_a - S
        delta_bid = S - R_b

        # Fill intensities (same form as main model)
        lam_ask = A * np.exp(-k * max(delta_ask, 0.0))
        lam_bid = A * np.exp(-k * max(delta_bid, 0.0))
        p_fill_ask = lam_ask * dt
        p_fill_bid = lam_bid * dt

        # Fill events
        if u_ask[i] < p_fill_ask:
            q -= 1.0
            X += R_a
        if u_bid[i] < p_fill_bid:
            q += 1.0
            X -= R_b

        # GBM price update (exact lognormal)
        S = S * np.exp(-0.5 * sigma ** 2 * dt + sigma * np.sqrt(dt) * Z[i])

        if store_path:
            times[i + 1] = (i + 1) * dt
            S_arr[i + 1] = S
            R_a_arr[i + 1] = appendix_reservation_ask(S, q, gamma, sigma,
                                                        T - (i + 1) * dt)
            R_b_arr[i + 1] = appendix_reservation_bid(S, q, gamma, sigma,
                                                        T - (i + 1) * dt)
            q_arr[i + 1] = q

    if store_path:
        R_a_arr[0] = appendix_reservation_ask(S0, q0, gamma, sigma, T)
        R_b_arr[0] = appendix_reservation_bid(S0, q0, gamma, sigma, T)

    profit = X + q * S
    result = {"profit": profit, "final_q": q}
    if store_path:
        result.update({
            "times": times,
            "S": S_arr,
            "R_a": R_a_arr,
            "R_b": R_b_arr,
            "q": q_arr,
        })
    return result


def run_appendix_monte_carlo(
    gamma: float,
    sigma: float = 2.0,
    T: float = 1.0,
    dt: float = 0.005,
    N: int = 200,
    S0: float = 100.0,
    q0: int = 0,
    X0: float = 0.0,
    A: float = 140.0,
    k: float = 1.5,
    n_paths: int = 1000,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run Monte Carlo simulation for the appendix GBM model.

    Parameters
    ----------
    gamma : float
        Risk aversion.
    n_paths : int
        Number of paths.
    seed : int, optional
        Random seed.

    Returns
    -------
    profits : np.ndarray
    final_qs : np.ndarray
    """
    rng = np.random.default_rng(seed)
    profits = np.empty(n_paths)
    final_qs = np.empty(n_paths)

    for i in range(n_paths):
        result = simulate_appendix_path(
            gamma=gamma, sigma=sigma, T=T, dt=dt, N=N,
            S0=S0, q0=q0, X0=X0, A=A, k=k,
            rng=rng, store_path=False,
        )
        profits[i] = result["profit"]
        final_qs[i] = result["final_q"]

    return profits, final_qs


def compute_reservation_price_grid(
    gamma: float,
    sigma: float,
    T: float,
    s: float = 100.0,
    q_range: Tuple[float, float] = (-5.0, 5.0),
    t_range: Tuple[float, float] = (0.0, 1.0),
    n_q: int = 50,
    n_t: int = 50,
) -> Dict:
    """
    Compute appendix reservation prices over a grid of (q, t) values.

    Parameters
    ----------
    gamma : float
        Risk aversion.
    sigma : float
        Volatility.
    T : float
        Horizon.
    s : float
        Fixed stock price for the grid.
    q_range : tuple
        (min_q, max_q).
    t_range : tuple
        (min_t, max_t).
    n_q, n_t : int
        Grid resolution.

    Returns
    -------
    dict
        Grid arrays and computed reservation prices.
    """
    q_vals = np.linspace(q_range[0], q_range[1], n_q)
    t_vals = np.linspace(t_range[0], min(t_range[1], T * 0.999), n_t)
    Q, Tv = np.meshgrid(q_vals, t_vals)
    T_minus_t = T - Tv

    adj = gamma * s ** 2 * (np.exp(sigma ** 2 * T_minus_t) - 1.0)
    R_a = s + ((1.0 - 2.0 * Q) / 2.0) * adj
    R_b = s + ((-1.0 - 2.0 * Q) / 2.0) * adj
    R_mid = (R_a + R_b) / 2.0

    return {
        "q_vals": q_vals,
        "t_vals": t_vals,
        "Q": Q,
        "T": Tv,
        "R_a": R_a,
        "R_b": R_b,
        "R_mid": R_mid,
        "spread": R_a - R_b,
    }
