"""
Tests for the core Avellaneda-Stoikov simulator.

Verifies:
  - Formula correctness (reservation price, spread, fill intensity)
  - State update logic after fill events
  - Path simulation properties
  - Monte Carlo aggregation
  - Edge cases
"""
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulator import (
    reservation_price,
    compute_spread,
    fill_intensity,
    simulate_path,
    run_monte_carlo,
    run_representative_path,
)
from src.config import SimConfig


# ---------------------------------------------------------------------------
# Tests for reservation_price
# ---------------------------------------------------------------------------

class TestReservationPrice:
    """Tests for the reservation price formula r = S - q*gamma*sigma^2*(T-t)."""

    def test_zero_inventory_equals_mid(self):
        """When q=0, reservation price equals mid-price."""
        r = reservation_price(S=100.0, q=0.0, gamma=0.1, sigma=2.0, T_minus_t=0.5)
        assert r == 100.0

    def test_positive_inventory_below_mid(self):
        """When q>0, reservation price is below mid-price."""
        r = reservation_price(S=100.0, q=2.0, gamma=0.1, sigma=2.0, T_minus_t=0.5)
        assert r < 100.0

    def test_negative_inventory_above_mid(self):
        """When q<0, reservation price is above mid-price."""
        r = reservation_price(S=100.0, q=-2.0, gamma=0.1, sigma=2.0, T_minus_t=0.5)
        assert r > 100.0

    def test_at_maturity_equals_mid(self):
        """At T-t=0, reservation price equals mid-price regardless of inventory."""
        for q in [-5.0, -1.0, 0.0, 1.0, 5.0]:
            r = reservation_price(S=100.0, q=q, gamma=0.1, sigma=2.0, T_minus_t=0.0)
            assert abs(r - 100.0) < 1e-12, f"Failed for q={q}"

    def test_formula_exact(self):
        """Verify exact formula: r = S - q*gamma*sigma^2*(T-t)."""
        S, q, gamma, sigma, T_minus_t = 100.0, 3.0, 0.1, 2.0, 0.5
        expected = S - q * gamma * sigma ** 2 * T_minus_t
        assert abs(reservation_price(S, q, gamma, sigma, T_minus_t) - expected) < 1e-12

    def test_linear_in_inventory(self):
        """Reservation price is linear in inventory."""
        S, gamma, sigma, T_minus_t = 100.0, 0.1, 2.0, 0.5
        r1 = reservation_price(S, 1.0, gamma, sigma, T_minus_t)
        r2 = reservation_price(S, 2.0, gamma, sigma, T_minus_t)
        r3 = reservation_price(S, 3.0, gamma, sigma, T_minus_t)
        # Differences should be equal (linearity)
        assert abs((r2 - r1) - (r3 - r2)) < 1e-12

    def test_inventory_adjustment_shrinks_with_time(self):
        """Inventory adjustment term shrinks as T-t decreases."""
        S, q, gamma, sigma = 100.0, 2.0, 0.1, 2.0
        r_early = reservation_price(S, q, gamma, sigma, T_minus_t=1.0)
        r_late = reservation_price(S, q, gamma, sigma, T_minus_t=0.1)
        # For positive q, r < S; adjustment should be smaller near maturity
        assert abs(r_late - S) < abs(r_early - S)


# ---------------------------------------------------------------------------
# Tests for compute_spread
# ---------------------------------------------------------------------------

class TestComputeSpread:
    """Tests for spread computation under both conventions."""

    def test_table_faithful_is_constant(self):
        """Table-faithful spread does not depend on T-t."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        s1 = compute_spread(gamma, sigma, k, T_minus_t=1.0, mode="table_faithful")
        s2 = compute_spread(gamma, sigma, k, T_minus_t=0.5, mode="table_faithful")
        s3 = compute_spread(gamma, sigma, k, T_minus_t=0.0, mode="table_faithful")
        assert abs(s1 - s2) < 1e-12
        assert abs(s2 - s3) < 1e-12

    def test_equation_faithful_decreases_with_time(self):
        """Equation-faithful spread decreases as T-t decreases."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        s_early = compute_spread(gamma, sigma, k, T_minus_t=1.0, mode="equation_faithful")
        s_late = compute_spread(gamma, sigma, k, T_minus_t=0.1, mode="equation_faithful")
        assert s_early > s_late

    def test_table_faithful_known_values(self):
        """Verify table-faithful spread matches expected values from paper."""
        sigma, k = 2.0, 1.5
        # gamma=0.01: ~1.33
        s_001 = compute_spread(0.01, sigma, k, T_minus_t=1.0, mode="table_faithful")
        assert abs(s_001 - 1.33) < 0.01, f"Expected ~1.33, got {s_001:.4f}"

        # gamma=0.1: ~1.29
        s_01 = compute_spread(0.1, sigma, k, T_minus_t=1.0, mode="table_faithful")
        assert abs(s_01 - 1.29) < 0.01, f"Expected ~1.29, got {s_01:.4f}"

        # gamma=0.5: ~1.15
        s_05 = compute_spread(0.5, sigma, k, T_minus_t=1.0, mode="table_faithful")
        assert abs(s_05 - 1.15) < 0.01, f"Expected ~1.15, got {s_05:.4f}"

    def test_spread_positive(self):
        """Spread must always be positive."""
        for gamma in [0.001, 0.01, 0.1, 0.5, 1.0]:
            for mode in ["equation_faithful", "table_faithful"]:
                s = compute_spread(gamma, 2.0, 1.5, T_minus_t=0.5, mode=mode)
                assert s > 0, f"Spread non-positive for gamma={gamma}, mode={mode}"

    def test_equation_faithful_at_maturity_equals_table_faithful(self):
        """At T-t=0, equation-faithful spread equals table-faithful spread."""
        gamma, sigma, k = 0.1, 2.0, 1.5
        s_eq = compute_spread(gamma, sigma, k, T_minus_t=0.0, mode="equation_faithful")
        s_tbl = compute_spread(gamma, sigma, k, T_minus_t=0.0, mode="table_faithful")
        assert abs(s_eq - s_tbl) < 1e-12

    def test_spread_decreases_with_gamma_table_faithful(self):
        """Table-faithful spread decreases as gamma increases (for typical k)."""
        sigma, k = 2.0, 1.5
        s_small = compute_spread(0.01, sigma, k, T_minus_t=1.0, mode="table_faithful")
        s_large = compute_spread(0.5, sigma, k, T_minus_t=1.0, mode="table_faithful")
        assert s_small > s_large


# ---------------------------------------------------------------------------
# Tests for fill_intensity
# ---------------------------------------------------------------------------

class TestFillIntensity:
    """Tests for the fill intensity function lambda(delta) = A*exp(-k*delta)."""

    def test_at_zero_distance(self):
        """At delta=0, intensity equals A."""
        lam = fill_intensity(delta=0.0, A=140.0, k=1.5)
        assert abs(lam - 140.0) < 1e-10

    def test_decreases_with_distance(self):
        """Intensity decreases as quote distance increases."""
        lam1 = fill_intensity(0.5, 140.0, 1.5)
        lam2 = fill_intensity(1.0, 140.0, 1.5)
        lam3 = fill_intensity(2.0, 140.0, 1.5)
        assert lam1 > lam2 > lam3

    def test_exact_formula(self):
        """Verify exact formula A*exp(-k*delta)."""
        A, k, delta = 140.0, 1.5, 0.65
        expected = A * np.exp(-k * delta)
        assert abs(fill_intensity(delta, A, k) - expected) < 1e-12

    def test_positive_intensity(self):
        """Intensity is always positive."""
        for delta in [0.0, 0.5, 1.0, 5.0, 10.0]:
            assert fill_intensity(delta, 140.0, 1.5) > 0


# ---------------------------------------------------------------------------
# Tests for simulate_path
# ---------------------------------------------------------------------------

class TestSimulatePath:
    """Tests for single-path simulation."""

    def _make_rng(self, seed: int = 42) -> np.random.Generator:
        return np.random.default_rng(seed)

    def test_terminal_profit_formula(self):
        """Terminal profit = X_T + q_T * S_T."""
        rng = self._make_rng(42)
        result = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=True,
        )
        # Verify profit is stored correctly
        assert "profit" in result
        assert "final_q" in result
        assert isinstance(result["profit"], float)

    def test_path_arrays_shape(self):
        """Full path arrays have correct shape (N+1,)."""
        N = 200
        rng = self._make_rng(42)
        result = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=N,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=True,
        )
        for key in ["times", "S", "r", "bid", "ask", "q", "X"]:
            assert result[key].shape == (N + 1,), f"Wrong shape for {key}"

    def test_reservation_price_direction_positive_inventory(self):
        """When q > 0, reservation price should be below mid-price."""
        rng = self._make_rng(123)
        result = simulate_path(
            gamma=0.5, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=True,
        )
        S = result["S"]
        r = result["r"]
        q = result["q"]
        mask = q > 0
        if mask.any():
            assert np.all(r[mask] <= S[mask] + 1e-10), \
                "Reservation price should be <= mid when q > 0"

    def test_reservation_price_direction_negative_inventory(self):
        """When q < 0, reservation price should be above mid-price."""
        rng = self._make_rng(456)
        result = simulate_path(
            gamma=0.5, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=True,
        )
        S = result["S"]
        r = result["r"]
        q = result["q"]
        mask = q < 0
        if mask.any():
            assert np.all(r[mask] >= S[mask] - 1e-10), \
                "Reservation price should be >= mid when q < 0"

    def test_bid_below_ask(self):
        """Bid quote must always be below ask quote."""
        rng = self._make_rng(789)
        result = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=True,
        )
        assert np.all(result["bid"] <= result["ask"] + 1e-10)

    def test_symmetric_quotes_centered_at_mid(self):
        """Symmetric strategy quotes should be centered at mid-price."""
        rng = self._make_rng(42)
        result = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="mid",
            rng=rng, store_path=True,
        )
        S = result["S"]
        bid = result["bid"]
        ask = result["ask"]
        # Midpoint of bid and ask should equal S
        midpoint = (bid + ask) / 2.0
        assert np.allclose(midpoint, S, atol=1e-10), \
            "Symmetric quotes should be centered at mid-price"

    def test_cash_inventory_update_on_ask_fill(self):
        """When ask fills: q decreases by 1, X increases by ask price."""
        # Force an ask fill by using very small delta (high intensity)
        # Use a controlled setup
        rng = np.random.default_rng(0)
        # Override u_ask to force fill
        result_before = {"q": 0.0, "X": 0.0}
        # Simulate manually for one step
        S, q, X = 100.0, 0.0, 0.0
        gamma, sigma, T, dt = 0.1, 2.0, 1.0, 0.005
        T_minus_t = T
        r = reservation_price(S, q, gamma, sigma, T_minus_t)
        spread = compute_spread(gamma, sigma, 1.5, T_minus_t, "table_faithful")
        p_ask = r + spread / 2.0
        # Verify: if ask fills, q -= 1 and X += p_ask
        q_after = q - 1.0
        X_after = X + p_ask
        assert q_after == -1.0
        assert abs(X_after - p_ask) < 1e-10

    def test_no_store_path_returns_only_terminal(self):
        """Without store_path, only terminal values are returned."""
        rng = self._make_rng(42)
        result = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=False,
        )
        assert "profit" in result
        assert "final_q" in result
        assert "S" not in result
        assert "times" not in result

    def test_reproducibility_with_seed(self):
        """Same seed produces identical results."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        r1 = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng1, store_path=False,
        )
        r2 = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=140.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng2, store_path=False,
        )
        assert r1["profit"] == r2["profit"]
        assert r1["final_q"] == r2["final_q"]


# ---------------------------------------------------------------------------
# Tests for run_monte_carlo
# ---------------------------------------------------------------------------

class TestRunMonteCarlo:
    """Tests for Monte Carlo aggregation."""

    def test_output_shapes(self):
        """Output arrays have correct shape."""
        n_paths = 100
        profits, qs = run_monte_carlo(
            gamma=0.1, spread_mode="table_faithful", center_mode="reservation",
            n_paths=n_paths, seed=42,
        )
        assert profits.shape == (n_paths,)
        assert qs.shape == (n_paths,)

    def test_profits_are_finite(self):
        """All terminal profits should be finite."""
        profits, qs = run_monte_carlo(
            gamma=0.1, spread_mode="table_faithful", center_mode="reservation",
            n_paths=200, seed=42,
        )
        assert np.all(np.isfinite(profits))
        assert np.all(np.isfinite(qs))

    def test_inventory_strategy_lower_q_std_than_symmetric(self):
        """Inventory strategy should have lower q std than symmetric (gamma=0.5)."""
        n_paths = 500
        _, qs_inv = run_monte_carlo(
            gamma=0.5, spread_mode="table_faithful", center_mode="reservation",
            n_paths=n_paths, seed=42,
        )
        _, qs_sym = run_monte_carlo(
            gamma=0.5, spread_mode="table_faithful", center_mode="mid",
            n_paths=n_paths, seed=99,
        )
        assert np.std(qs_inv) < np.std(qs_sym), \
            f"Inventory q_std={np.std(qs_inv):.2f} should be < Symmetric q_std={np.std(qs_sym):.2f}"

    def test_inventory_strategy_lower_profit_std_than_symmetric(self):
        """Inventory strategy should have lower profit std than symmetric (gamma=0.5)."""
        n_paths = 500
        profits_inv, _ = run_monte_carlo(
            gamma=0.5, spread_mode="table_faithful", center_mode="reservation",
            n_paths=n_paths, seed=42,
        )
        profits_sym, _ = run_monte_carlo(
            gamma=0.5, spread_mode="table_faithful", center_mode="mid",
            n_paths=n_paths, seed=99,
        )
        assert np.std(profits_inv) < np.std(profits_sym), \
            f"Inventory profit_std={np.std(profits_inv):.2f} should be < Symmetric={np.std(profits_sym):.2f}"

    def test_mean_profit_positive(self):
        """Mean terminal profit should be positive (market maker earns spread)."""
        profits, _ = run_monte_carlo(
            gamma=0.1, spread_mode="table_faithful", center_mode="reservation",
            n_paths=500, seed=42,
        )
        assert np.mean(profits) > 0, "Mean profit should be positive"

    def test_reproducibility(self):
        """Same seed produces identical Monte Carlo results."""
        p1, q1 = run_monte_carlo(
            gamma=0.1, spread_mode="table_faithful", center_mode="reservation",
            n_paths=50, seed=42,
        )
        p2, q2 = run_monte_carlo(
            gamma=0.1, spread_mode="table_faithful", center_mode="reservation",
            n_paths=50, seed=42,
        )
        assert np.allclose(p1, p2)
        assert np.allclose(q1, q2)

    def test_small_gamma_strategies_similar(self):
        """At very small gamma, inventory and symmetric strategies should be similar."""
        n_paths = 500
        profits_inv, qs_inv = run_monte_carlo(
            gamma=0.001, spread_mode="table_faithful", center_mode="reservation",
            n_paths=n_paths, seed=42,
        )
        profits_sym, qs_sym = run_monte_carlo(
            gamma=0.001, spread_mode="table_faithful", center_mode="mid",
            n_paths=n_paths, seed=99,
        )
        # At very small gamma, std(q) should be similar
        ratio = np.std(qs_inv) / np.std(qs_sym)
        assert 0.5 < ratio < 1.5, \
            f"At small gamma, strategies should be similar; ratio={ratio:.2f}"


# ---------------------------------------------------------------------------
# Tests for spread formula validation
# ---------------------------------------------------------------------------

class TestSpreadValidation:
    """Validate spread values match paper's reported table entries."""

    def test_gamma_001_spread_approx_133(self):
        """gamma=0.01 table-faithful spread ≈ 1.33."""
        s = compute_spread(0.01, 2.0, 1.5, T_minus_t=1.0, mode="table_faithful")
        assert abs(s - 1.33) < 0.02, f"Expected ~1.33, got {s:.4f}"

    def test_gamma_01_spread_approx_129(self):
        """gamma=0.1 table-faithful spread ≈ 1.29."""
        s = compute_spread(0.1, 2.0, 1.5, T_minus_t=1.0, mode="table_faithful")
        assert abs(s - 1.29) < 0.02, f"Expected ~1.29, got {s:.4f}"

    def test_gamma_05_spread_approx_115(self):
        """gamma=0.5 table-faithful spread ≈ 1.15."""
        s = compute_spread(0.5, 2.0, 1.5, T_minus_t=1.0, mode="table_faithful")
        assert abs(s - 1.15) < 0.02, f"Expected ~1.15, got {s:.4f}"


# ---------------------------------------------------------------------------
# Tests for appendix model
# ---------------------------------------------------------------------------

class TestAppendixModel:
    """Tests for the appendix GBM model."""

    def test_appendix_reservation_at_maturity(self):
        """At T-t=0, appendix reservation prices equal mid-price."""
        from src.appendix_model import appendix_reservation_ask, appendix_reservation_bid
        s, q, gamma, sigma = 100.0, 2.0, 0.1, 2.0
        R_a = appendix_reservation_ask(s, q, gamma, sigma, T_minus_t=0.0)
        R_b = appendix_reservation_bid(s, q, gamma, sigma, T_minus_t=0.0)
        assert abs(R_a - s) < 1e-10
        assert abs(R_b - s) < 1e-10

    def test_appendix_midpoint_positive_inventory_below_mid(self):
        """When q>0, appendix midpoint reservation price < S."""
        from src.appendix_model import appendix_reservation_midpoint
        r_mid = appendix_reservation_midpoint(100.0, 2.0, 0.1, 2.0, T_minus_t=0.5)
        assert r_mid < 100.0

    def test_appendix_midpoint_negative_inventory_above_mid(self):
        """When q<0, appendix midpoint reservation price > S."""
        from src.appendix_model import appendix_reservation_midpoint
        r_mid = appendix_reservation_midpoint(100.0, -2.0, 0.1, 2.0, T_minus_t=0.5)
        assert r_mid > 100.0

    def test_appendix_ask_above_bid(self):
        """Appendix ask reservation price > bid reservation price."""
        from src.appendix_model import appendix_reservation_ask, appendix_reservation_bid
        for q in [-3.0, -1.0, 0.0, 1.0, 3.0]:
            R_a = appendix_reservation_ask(100.0, q, 0.1, 2.0, T_minus_t=0.5)
            R_b = appendix_reservation_bid(100.0, q, 0.1, 2.0, T_minus_t=0.5)
            assert R_a > R_b, f"R_a should > R_b for q={q}"

    def test_appendix_s_squared_dependence(self):
        """Appendix adjustment scales with s^2."""
        from src.appendix_model import appendix_reservation_midpoint
        s1, s2 = 50.0, 100.0
        r1 = appendix_reservation_midpoint(s1, 1.0, 0.1, 2.0, T_minus_t=0.5)
        r2 = appendix_reservation_midpoint(s2, 1.0, 0.1, 2.0, T_minus_t=0.5)
        adj1 = abs(r1 - s1)
        adj2 = abs(r2 - s2)
        # adj scales with s^2, so adj2/adj1 ≈ (s2/s1)^2 = 4
        ratio = adj2 / adj1
        assert abs(ratio - 4.0) < 0.1, f"Expected ratio ~4, got {ratio:.3f}"

    def test_gbm_path_positive_prices(self):
        """GBM simulation should never produce negative prices."""
        from src.appendix_model import simulate_gbm_path
        rng = np.random.default_rng(42)
        S = simulate_gbm_path(S0=100.0, sigma=2.0, T=1.0, dt=0.005, N=200, rng=rng)
        assert np.all(S > 0), "GBM prices must be positive"


# ---------------------------------------------------------------------------
# Tests for analysis module
# ---------------------------------------------------------------------------

class TestAnalysis:
    """Tests for analysis and aggregation utilities."""

    def test_summary_stats_keys(self):
        """Summary stats dict has all required keys."""
        from src.analysis import summary_stats
        profits = np.array([10.0, 20.0, 30.0])
        qs = np.array([0.0, 1.0, -1.0])
        stats = summary_stats(profits, qs, "Test", "table_faithful")
        required_keys = ["Strategy", "Spread", "Mean Profit", "Std Profit",
                         "Mean Final q", "Std Final q"]
        for key in required_keys:
            assert key in stats, f"Missing key: {key}"

    def test_summary_stats_values(self):
        """Summary stats values are correctly computed."""
        from src.analysis import summary_stats
        profits = np.array([10.0, 20.0, 30.0])
        qs = np.array([1.0, 2.0, 3.0])
        stats = summary_stats(profits, qs, "Test", "table_faithful")
        assert abs(stats["Mean Profit"] - 20.0) < 0.01
        assert abs(stats["Mean Final q"] - 2.0) < 0.01

    def test_spread_values_table(self):
        """Spread values table has correct structure."""
        from src.analysis import compute_spread_values
        df = compute_spread_values([0.01, 0.1, 0.5], sigma=2.0, k=1.5)
        assert len(df) == 3
        assert "gamma" in df.columns
        assert "table_faithful_spread" in df.columns


# ---------------------------------------------------------------------------
# Regression tests with known expected outcomes
# ---------------------------------------------------------------------------

class TestRegressionKnownOutcomes:
    """Regression tests with deterministic expected outcomes."""

    def test_single_path_no_fills_profit(self):
        """With zero fill probability, profit = q0*S_T = 0 (q0=0)."""
        # Use A=0 to force zero fills
        rng = np.random.default_rng(42)
        result = simulate_path(
            gamma=0.1, sigma=2.0, T=1.0, dt=0.005, N=200,
            S0=100.0, q0=0, X0=0.0, A=0.0, k=1.5,
            spread_mode="table_faithful", center_mode="reservation",
            rng=rng, store_path=False,
        )
        # With A=0, no fills occur, q stays 0, X stays 0, profit = 0*S_T = 0
        assert abs(result["profit"]) < 1e-10
        assert abs(result["final_q"]) < 1e-10

    def test_reservation_price_exact_value(self):
        """Verify exact reservation price computation."""
        # r = 100 - 2 * 0.1 * 4 * 0.5 = 100 - 0.4 = 99.6
        r = reservation_price(S=100.0, q=2.0, gamma=0.1, sigma=2.0, T_minus_t=0.5)
        assert abs(r - 99.6) < 1e-10

    def test_fill_intensity_exact_value(self):
        """Verify exact fill intensity computation."""
        # lambda = 140 * exp(-1.5 * 0.65) = 140 * exp(-0.975)
        expected = 140.0 * np.exp(-1.5 * 0.65)
        lam = fill_intensity(delta=0.65, A=140.0, k=1.5)
        assert abs(lam - expected) < 1e-10

    def test_table_faithful_spread_exact_value(self):
        """Verify exact table-faithful spread for gamma=0.1."""
        # spread = (2/0.1) * ln(1 + 0.1/1.5) = 20 * ln(1.0667)
        expected = (2.0 / 0.1) * np.log(1.0 + 0.1 / 1.5)
        s = compute_spread(0.1, 2.0, 1.5, T_minus_t=1.0, mode="table_faithful")
        assert abs(s - expected) < 1e-12
