"""
Global configuration for the Adaptive Limit Order Simulator.

All parameters are centralized here for reproducibility and easy experimentation.
"""
from dataclasses import dataclass, field


@dataclass
class SimulationConfig:
    """Master configuration for the entire simulation pipeline."""

    # --- Random seed ---
    seed: int = 42

    # --- Order book parameters ---
    tick_size: float = 0.01          # Minimum price increment
    initial_mid_price: float = 100.0 # Starting mid-price
    num_levels: int = 20             # Number of price levels per side to initialize
    initial_depth: int = 50          # Initial quantity at each level

    # --- Order flow (Poisson) parameters ---
    market_order_intensity: float = 1.0   # Base arrival rate for market orders (per second)
    limit_order_intensity: float = 3.0    # Base arrival rate for limit orders (per second)
    cancel_intensity: float = 1.5         # Base arrival rate for cancellations (per second)
    intensity_mean_reversion: float = 0.1 # Mean-reversion speed for intensity process
    intensity_volatility: float = 0.3     # Volatility of intensity fluctuations
    order_size_mean: int = 10             # Mean order size (geometric distribution)

    # --- Queue position / birth-death parameters ---
    queue_arrival_rate: float = 2.0   # Rate of new orders joining queue ahead (births)
    queue_departure_rate: float = 1.5 # Rate of orders leaving queue ahead via cancel (deaths)

    # --- Bayesian fill model parameters ---
    prior_alpha: float = 1.0   # Beta prior α (successes)
    prior_beta: float = 1.0    # Beta prior β (failures)
    decay_factor: float = 0.995 # Exponential forgetting factor per observation
    num_feature_bins: int = 5   # Discretization bins for continuous features

    # --- Placement optimizer parameters ---
    opportunity_cost_per_second: float = 0.001  # Cost of not being filled, per second
    max_wait_time: float = 60.0                 # Maximum time to wait for fill (seconds)
    num_price_levels_to_search: int = 10        # How many levels away from mid to evaluate

    # --- Backtest parameters ---
    simulation_duration: float = 3600.0  # Total simulation time in seconds (1 hour)
    rebalance_interval: float = 5.0      # Re-evaluate placement every N seconds
    num_trials: int = 1                  # Number of independent backtest runs

    # --- Visualization ---
    figure_dir: str = "figures"
    dpi: int = 150


# Singleton config instance
DEFAULT_CONFIG = SimulationConfig()
