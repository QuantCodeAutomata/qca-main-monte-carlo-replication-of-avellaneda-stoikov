"""
Core Monte Carlo simulator for the Avellaneda-Stoikov finite-horizon
market-making model.

Custom implementation — Context7 found no library equivalent for this
specific stochastic control simulation (paper: Avellaneda & Stoikov 2008).

Implements:
  - Reservation price: r(S,q,t) = S - q*gamma*sigma^2*(T-t)
  - Equation-faithful spread: gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)
  - Table-faithful spread: (2/gamma)*ln(1 + gamma/k)  [constant in time]
  - Fill intensity: lambda(delta) = A * exp(-k * delta)
  - Binomial mid-price: S += sigma*sqrt(dt) * epsilon, epsilon in {-1, +1}
  - Terminal profit: Pi_T = X_T + q_T * S_T
"""
from __future__ import annotations

import numpy as np
from typing import Literal, Tuple, Optional
import warnings


SpreadMode = Literal["equation_faithful", "table_faithful"]
CenterMode = Literal["reservation", "mid"]


# ---------------------------------------------------------------------------
# Formula helpers
# ---------------------------------------------------------------------------

def reservation_price(S: float, q: float, gamma: float, sigma: float,
                      T_minus_t: float) -> float:
    """
    Compute the Avellaneda-Stoikov reservation (indifference) price.

    r(S, q, t) = S - q * gamma * sigma^2 * (T - t)

    Parameters
    ----------
    S : float
        Current mid-price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Mid-price volatility.
    T_minus_t : float
        Remaining time to horizon (T - t).

    Returns
    -------
    float
        Reservation price.
    """
    return S - q * gamma * sigma ** 2 * T_minus_t


def compute_spread(gamma: float, sigma: float, k: float,
                   T_minus_t: float,
                   mode: SpreadMode = "equation_faithful") -> float:
    """
    Compute the quoting spread under the chosen convention.

    Equation-faithful (finite-horizon):
        spread(t) = gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)

    Table-faithful (constant, matches paper's reported table values):
        spread = (2/gamma)*ln(1 + gamma/k)

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Mid-price volatility.
    k : float
        Intensity decay parameter.
    T_minus_t : float
        Remaining time to horizon.
    mode : SpreadMode
        'equation_faithful' or 'table_faithful'.

    Returns
    -------
    float
        Total bid-ask spread.
    """
    liquidity_term = (2.0 / gamma) * np.log(1.0 + gamma / k)
    if mode == "equation_faithful":
        return gamma * sigma ** 2 * T_minus_t + liquidity_term
    else:  # table_faithful
        return liquidity_term


def fill_intensity(delta: float, A: float, k: float) -> float:
    """
    Compute the Poisson arrival intensity for a quote at distance delta.

    lambda(delta) = A * exp(-k * delta)

    Parameters
    ----------
    delta : float
        Quote distance from mid-price (>= 0 for well-placed quotes).
    A : float
        Intensity scale parameter.
    k : float
        Intensity decay parameter.

    Returns
    -------
    float
        Arrival intensity.
    """
    return A * np.exp(-k * delta)


# ---------------------------------------------------------------------------
# Single-path simulator
# ---------------------------------------------------------------------------

def simulate_path(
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
    spread_mode: SpreadMode,
    center_mode: CenterMode,
    rng: np.random.Generator,
    store_path: bool = False,
) -> dict:
    """
    Simulate one path of the Avellaneda-Stoikov market-making model.

    Step ordering (faithful to paper):
      1. Observe state (S, q, t).
      2. Compute reservation price r.
      3. Compute spread.
      4. Construct bid/ask quotes.
      5. Compute fill intensities and Bernoulli probabilities.
      6. Draw independent fill events for ask and bid.
      7. Update cash X and inventory q.
      8. Update mid-price S (binomial increment).
      9. Advance time.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    dt : float
        Time step.
    N : int
        Number of steps.
    S0 : float
        Initial mid-price.
    q0 : int
        Initial inventory.
    X0 : float
        Initial cash.
    A : float
        Intensity scale.
    k : float
        Intensity decay.
    spread_mode : SpreadMode
        Spread convention.
    center_mode : CenterMode
        'reservation' for inventory strategy, 'mid' for symmetric benchmark.
    rng : np.random.Generator
        Random number generator.
    store_path : bool
        If True, store full path arrays; otherwise only terminal values.

    Returns
    -------
    dict
        Keys: 'profit', 'final_q', and optionally full path arrays.
    """
    S = float(S0)
    q = float(q0)
    X = float(X0)

    if store_path:
        times = np.empty(N + 1)
        S_arr = np.empty(N + 1)
        r_arr = np.empty(N + 1)
        bid_arr = np.empty(N + 1)
        ask_arr = np.empty(N + 1)
        q_arr = np.empty(N + 1, dtype=float)
        X_arr = np.empty(N + 1)

        times[0] = 0.0
        S_arr[0] = S
        q_arr[0] = q
        X_arr[0] = X

    # Pre-draw random numbers for speed
    epsilon = rng.choice([-1.0, 1.0], size=N)          # mid-price increments
    u_ask = rng.uniform(0.0, 1.0, size=N)               # ask fill draws
    u_bid = rng.uniform(0.0, 1.0, size=N)               # bid fill draws

    sigma_sqrt_dt = sigma * np.sqrt(dt)
    prob_violations = 0

    for i in range(N):
        t = i * dt
        T_minus_t = T - t

        # Step 2: reservation price
        r = reservation_price(S, q, gamma, sigma, T_minus_t)

        # Step 3: spread
        spread = compute_spread(gamma, sigma, k, T_minus_t, spread_mode)
        half_spread = spread / 2.0

        # Step 4: quotes
        if center_mode == "reservation":
            p_ask = r + half_spread
            p_bid = r - half_spread
        else:  # symmetric benchmark centered at mid
            p_ask = S + half_spread
            p_bid = S - half_spread

        # Quote distances from mid-price
        delta_ask = p_ask - S
        delta_bid = S - p_bid

        # Step 5: fill intensities and probabilities
        lam_ask = fill_intensity(delta_ask, A, k)
        lam_bid = fill_intensity(delta_bid, A, k)
        p_fill_ask = lam_ask * dt
        p_fill_bid = lam_bid * dt

        # Log violations (do not clamp per paper instructions)
        if p_fill_ask > 1.0 or p_fill_bid > 1.0:
            prob_violations += 1

        # Step 6-7: fill events and state updates
        ask_filled = u_ask[i] < p_fill_ask
        bid_filled = u_bid[i] < p_fill_bid

        if ask_filled:
            q -= 1.0
            X += p_ask
        if bid_filled:
            q += 1.0
            X -= p_bid

        # Step 8: mid-price update (binomial Brownian approximation)
        S += sigma_sqrt_dt * epsilon[i]

        if store_path:
            times[i + 1] = (i + 1) * dt
            S_arr[i + 1] = S
            r_arr[i + 1] = reservation_price(S, q, gamma, sigma, T - (i + 1) * dt)
            # Recompute quotes at new state for storage
            sp_next = compute_spread(gamma, sigma, k, T - (i + 1) * dt, spread_mode)
            if center_mode == "reservation":
                r_next = reservation_price(S, q, gamma, sigma, T - (i + 1) * dt)
                bid_arr[i + 1] = r_next - sp_next / 2.0
                ask_arr[i + 1] = r_next + sp_next / 2.0
            else:
                bid_arr[i + 1] = S - sp_next / 2.0
                ask_arr[i + 1] = S + sp_next / 2.0
            q_arr[i + 1] = q
            X_arr[i + 1] = X

    # Fill initial path values for quotes/r
    if store_path:
        sp0 = compute_spread(gamma, sigma, k, T, spread_mode)
        r0 = reservation_price(S0, q0, gamma, sigma, T)
        if center_mode == "reservation":
            bid_arr[0] = r0 - sp0 / 2.0
            ask_arr[0] = r0 + sp0 / 2.0
        else:
            bid_arr[0] = S0 - sp0 / 2.0
            ask_arr[0] = S0 + sp0 / 2.0
        r_arr[0] = r0

    # Terminal profit
    profit = X + q * S

    if prob_violations > 0:
        warnings.warn(
            f"Fill probability exceeded 1.0 in {prob_violations} steps "
            f"(gamma={gamma}, spread_mode={spread_mode}). "
            "Paper does not impose clamping; results may be slightly biased.",
            RuntimeWarning,
            stacklevel=2,
        )

    result = {"profit": profit, "final_q": q}
    if store_path:
        result.update({
            "times": times,
            "S": S_arr,
            "r": r_arr,
            "bid": bid_arr,
            "ask": ask_arr,
            "q": q_arr,
            "X": X_arr,
        })
    return result


# ---------------------------------------------------------------------------
# Monte Carlo runner
# ---------------------------------------------------------------------------

def run_monte_carlo(
    gamma: float,
    spread_mode: SpreadMode,
    center_mode: CenterMode,
    n_paths: int,
    S0: float = 100.0,
    T: float = 1.0,
    sigma: float = 2.0,
    dt: float = 0.005,
    N: int = 200,
    q0: int = 0,
    X0: float = 0.0,
    A: float = 140.0,
    k: float = 1.5,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run Monte Carlo simulation for a given strategy configuration.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    spread_mode : SpreadMode
        Spread convention.
    center_mode : CenterMode
        Quote centering: 'reservation' or 'mid'.
    n_paths : int
        Number of Monte Carlo paths.
    S0, T, sigma, dt, N, q0, X0, A, k : float/int
        Model parameters.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    profits : np.ndarray, shape (n_paths,)
        Terminal profits for each path.
    final_qs : np.ndarray, shape (n_paths,)
        Terminal inventories for each path.
    """
    rng = np.random.default_rng(seed)
    profits = np.empty(n_paths)
    final_qs = np.empty(n_paths)

    for i in range(n_paths):
        result = simulate_path(
            gamma=gamma, sigma=sigma, T=T, dt=dt, N=N,
            S0=S0, q0=q0, X0=X0, A=A, k=k,
            spread_mode=spread_mode, center_mode=center_mode,
            rng=rng, store_path=False,
        )
        profits[i] = result["profit"]
        final_qs[i] = result["final_q"]

    return profits, final_qs


def run_representative_path(
    gamma: float,
    spread_mode: SpreadMode,
    center_mode: CenterMode = "reservation",
    S0: float = 100.0,
    T: float = 1.0,
    sigma: float = 2.0,
    dt: float = 0.005,
    N: int = 200,
    q0: int = 0,
    X0: float = 0.0,
    A: float = 140.0,
    k: float = 1.5,
    seed: Optional[int] = None,
) -> dict:
    """
    Simulate one full path with complete state history for visualization.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    spread_mode : SpreadMode
        Spread convention.
    center_mode : CenterMode
        Quote centering strategy.
    seed : int, optional
        Random seed.

    Returns
    -------
    dict
        Full path arrays: times, S, r, bid, ask, q, X.
    """
    rng = np.random.default_rng(seed)
    return simulate_path(
        gamma=gamma, sigma=sigma, T=T, dt=dt, N=N,
        S0=S0, q0=q0, X0=X0, A=A, k=k,
        spread_mode=spread_mode, center_mode=center_mode,
        rng=rng, store_path=True,
    )
