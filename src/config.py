"""
Configuration parameters for Avellaneda-Stoikov market making replication.

All parameters follow the paper's specification exactly.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class SimConfig:
    """Simulation parameters for Avellaneda-Stoikov model."""

    # Mid-price initial value
    S0: float = 100.0
    # Terminal horizon
    T: float = 1.0
    # Volatility
    sigma: float = 2.0
    # Time step
    dt: float = 0.005
    # Number of time steps (T / dt)
    N: int = 200
    # Initial inventory
    q0: int = 0
    # Initial cash
    X0: float = 0.0
    # Arrival intensity scale parameter
    A: float = 140.0
    # Arrival intensity decay parameter
    k: float = 1.5
    # Risk aversion values to test
    gamma_values: List[float] = field(default_factory=lambda: [0.01, 0.1, 0.5])
    # Number of Monte Carlo paths per strategy per gamma
    n_paths: int = 1000
    # Random seed for reproducibility
    seed: int = 42


# Default configuration instance
DEFAULT_CONFIG = SimConfig()
