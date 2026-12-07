#Cuckoo Search
import math
import numpy as np


class RenewableDispatchOptimizer:
    """
    Cuckoo Search Algorithm (CSA) for Optimal Renewable Energy Distribution
    (Economic Load Dispatch across Solar PV, Wind, Battery Storage, and Grid).
    """

    def __init__(
        self,
        n_nests=35,
        max_iter=400,
        pa=0.25,
        beta=1.5,
        alpha=0.05,
        seed=42,
    ):
        self.n_nests = n_nests      # Number of host nests (candidate solutions)
        self.max_iter = max_iter    # Maximum generations
        self.pa = pa                # Discovery/abandonment probability (0 < pa < 1)
        self.beta = beta            # Levy exponent (1 < beta <= 2)
        self.alpha = alpha          # Step-size scaling factor
        self.rng = np.random.default_rng(seed)

    def _levy_flight(self, dim):
        """Generate Levy flight step vector via Mantegna's algorithm."""
        num = math.gamma(1 + self.beta) * math.sin(math.pi * self.beta / 2)
        den = (
            math.gamma((1 + self.beta) / 2)
            * self.beta
            * (2 ** ((self.beta - 1) / 2))
        )
        sigma_u = (num / den) ** (1 / self.beta)

        u = self.rng.normal(0.0, sigma_u, size=dim)
        v = self.rng.normal(0.0, 1.0, size=dim)
        return u / (np.abs(v) ** (1 / self.beta))

    def optimize(self, objective_func, bounds):
        """
        Run Cuckoo Search within given DER capacity bounds.

        Parameters
        ----------
        objective_func : callable
            Cost + penalty function accepting a 1D array of power dispatches (kW).
        bounds : list of tuple (min_kw, max_kw)
            Operating limits for each distributed energy resource.
        """
        bounds = np.asarray(bounds, dtype=float)
        low, high = bounds[:, 0], bounds[:, 1]
        dim = len(bounds)
        span = high - low

        # 1. Initialize host nests uniformly within capacity bounds
        nests = self.rng.uniform(low, high, size=(self.n_nests, dim))
        fitness = np.array([objective_func(nest) for nest in nests])

        best_idx = int(np.argmin(fitness))
        best_nest = nests[best_idx].copy()
        best_fitness = fitness[best_idx]
        convergence = [best_fitness]

        # 2. Evolutionary optimization loop
        for _ in range(self.max_iter):
            # --- Phase A: Global Exploration via Levy Flights ---
            for i in range(self.n_nests):
                step = self._levy_flight(dim)
                if np.allclose(nests[i], best_nest):
                    step_size = self.alpha * step * span * 0.1
                else:
                    step_size = self.alpha * step * (nests[i] - best_nest)

                candidate = np.clip(nests[i] + step_size, low, high)
                cand_fitness = objective_func(candidate)

                # Compare against a randomly chosen host nest j
                j = int(self.rng.integers(0, self.n_nests))
                if cand_fitness < fitness[j]:
                    nests[j] = candidate
                    fitness[j] = cand_fitness

            # --- Phase B: Abandon Worst Nests (Discovery Probability pa) ---
            abandon_mask = self.rng.random((self.n_nests, dim)) < self.pa
            perm1 = self.rng.permutation(self.n_nests)
            perm2 = self.rng.permutation(self.n_nests)
            random_walk = self.rng.random((self.n_nests, 1)) * (
                nests[perm1] - nests[perm2]
            )

            new_nests = np.clip(nests + random_walk * abandon_mask, low, high)
            for i in range(self.n_nests):
                new_fit = objective_func(new_nests[i])
                if new_fit < fitness[i]:
                    nests[i] = new_nests[i]
                    fitness[i] = new_fit

            # --- Phase C: Track Global Best Nest ---
            curr_best_idx = int(np.argmin(fitness))
            if fitness[curr_best_idx] < best_fitness:
                best_fitness = fitness[curr_best_idx]
                best_nest = nests[curr_best_idx].copy()

            convergence.append(best_fitness)

        return best_nest, best_fitness, convergence


# =====================================================================
# Example: Microgrid / Distribution Feeder Renewable Dispatch
# =====================================================================
if __name__ == "__main__":
    sources = ["Solar PV", "Wind Turbine", "Battery (BESS)", "Utility Grid"]

    # Operating limits (kW) for the current 1-hour dispatch interval
    # Negative BESS limit allows battery charging during renewable surplus
    capacity_bounds = [
        (0.0, 250.0),    # Solar PV forecasted availability
        (0.0, 200.0),    # Wind turbine forecasted availability
        (-80.0, 120.0),  # BESS: -80 kW max charge, +120 kW max discharge
        (0.0, 300.0),    # Utility grid feeder import limit
    ]

    # Cost coefficients: linear O&M/tariff (INR/kWh) and quadratic wear/congestion
    linear_cost = np.array([0.80, 1.10, 2.20, 7.50])
    quad_cost = np.array([0.0015, 0.0020, 0.0040, 0.0080])

    # Feeder distribution line-loss coefficients (B-loss diagonal approximation)
    loss_coeff = np.array([0.00012, 0.00018, 0.00008, 0.00025])
    loss_tariff = 5.00  # Cost of line losses (INR/kWh)

    # Target distribution load demand (kW)
    load_demand_kw = 480.0

    def microgrid_dispatch_cost(power_vector):
        """Minimize generation + feeder loss cost subject to power balance."""
        abs_p = np.abs(power_vector)
        gen_cost = np.sum(linear_cost * abs_p + quad_cost * (power_vector ** 2))

        p_loss = np.sum(loss_coeff * (power_vector ** 2))
        network_loss_cost = loss_tariff * p_loss

        # Quadratic penalty enforcing sum(P_i) == P_load + P_loss
        mismatch = np.sum(power_vector) - (load_demand_kw + p_loss)
        penalty = 500.0 * (mismatch ** 2)

        return gen_cost + network_loss_cost + penalty

    optimizer = RenewableDispatchOptimizer(
        n_nests=35,
        max_iter=400,
        pa=0.25,
        beta=1.5,
        alpha=0.05,
        seed=42,
    )

    optimal_dispatch, _, _ = optimizer.optimize(
        objective_func=microgrid_dispatch_cost,
        bounds=capacity_bounds,
    )

    total_supplied = np.sum(optimal_dispatch)
    total_losses = np.sum(loss_coeff * (optimal_dispatch ** 2))
    net_delivered = total_supplied - total_losses
    hourly_cost = (
        np.sum(
            linear_cost * np.abs(optimal_dispatch)
            + quad_cost * (optimal_dispatch ** 2)
        )
        + loss_tariff * total_losses
    )

    print("=== Optimal Renewable Energy Distribution Schedule ===")
    for name, power, (p_min, p_max) in zip(sources, optimal_dispatch, capacity_bounds):
        print(f"{name:<16}: {power:8.2f} kW  (Limits: [{p_min:>5.1f}, {p_max:>5.1f}] kW)")

    print("-" * 54)
    print(f"Target Load Demand : {load_demand_kw:8.2f} kW")
    print(f"Distribution Losses: {total_losses:8.2f} kW")
    print(f"Net Power Delivered: {net_delivered:8.2f} kW")
    print(f"Total Hourly Cost  : INR {hourly_cost:8.2f}/hr")