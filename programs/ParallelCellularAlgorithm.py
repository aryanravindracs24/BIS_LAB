#Parallel Cellular Algorithm
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np


class GaussianSurrogateAI:
    """
    Lightweight Kernel Ridge / Gaussian Process surrogate trained on
    accumulated wet-lab assay results to guide closed-loop exploration.
    """

    def __init__(self, length_scale=0.35, noise_reg=1e-3, kappa=1.25):
        self.length_scale = length_scale
        self.noise_reg = noise_reg
        self.kappa = kappa
        self.X_train = None
        self.y_train = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.alpha = None
        self.K_reg = None

    def _rbf_kernel(self, A, B):
        sq_dist = (
            np.sum(A ** 2, axis=1, keepdims=True)
            + np.sum(B ** 2, axis=1)
            - 2.0 * (A @ B.T)
        )
        return np.exp(-np.maximum(sq_dist, 0.0) / (2.0 * self.length_scale ** 2))

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y)) if np.std(y) > 1e-8 else 1.0
        y_norm = (y - self.y_mean) / self.y_std

        K = self._rbf_kernel(self.X_train, self.X_train)
        self.K_reg = K + self.noise_reg * np.eye(len(self.X_train))
        self.alpha = np.linalg.solve(self.K_reg, y_norm)

    def acquisition_ucb(self, X_candidates):
        """Return Upper Confidence Bound (exploitation + uncertainty) scores."""
        K_star = self._rbf_kernel(X_candidates, self.X_train)
        mean_norm = K_star @ self.alpha
        mean = mean_norm * self.y_std + self.y_mean

        v = np.linalg.solve(self.K_reg, K_star.T)
        var = np.maximum(0.0, 1.0 - np.sum(K_star * v.T, axis=1))
        std = np.sqrt(var) * self.y_std
        return mean + self.kappa * std


class ParallelCellularLabDiscovery:
    """
    Parallel Cellular Evolutionary Algorithm coupled with an AI Surrogate
    for Closed-Loop Autonomous Laboratory Discovery.
    """

    def __init__(
        self,
        grid_shape=(6, 6),
        n_cycles=14,
        surrogate_candidates=15,
        mutation_rate=0.35,
        mutation_scale=0.12,
        n_workers=12,
        seed=42,
    ):
        self.rows, self.cols = grid_shape
        self.n_cycles = n_cycles
        self.surrogate_candidates = surrogate_candidates
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.n_workers = n_workers
        self.rng = np.random.default_rng(seed)
        self.surrogate = GaussianSurrogateAI()

    def _von_neumann_neighbors(self, r, c):
        """Return toroidal 4-neighbor coordinates + center cell."""
        return [
            (r, c),
            ((r - 1) % self.rows, c),
            ((r + 1) % self.rows, c),
            (r, (c - 1) % self.cols),
            (r, (c + 1) % self.cols),
        ]

    @staticmethod
    def _from_unit(U, low, span):
        return low + U * span

    def _run_parallel_plate_assays(self, reactor_batch, assay_fn):
        """Dispatch a full microplate batch concurrently across parallel workers."""
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = [
                executor.submit(assay_fn, idx, formulation)
                for idx, formulation in enumerate(reactor_batch)
            ]
            return np.array([f.result() for f in futures], dtype=float)

    def discover(self, assay_fn, bounds):
        """
        Execute the closed-loop autonomous discovery campaign.

        Parameters
        ----------
        assay_fn : callable(reactor_id, formulation) -> float
            Wet-lab experiment execution function returning measured performance.
        bounds : list of tuple (min_val, max_val)
            Synthesis parameter ranges.
        """
        bounds = np.asarray(bounds, dtype=float)
        low, high = bounds[:, 0], bounds[:, 1]
        span = high - low
        dim = len(bounds)
        n_cells = self.rows * self.cols

        # Cycle 0: Initial random screening across all cellular reactors
        grid_unit = self.rng.random((self.rows, self.cols, dim))
        initial_batch = self._from_unit(grid_unit.reshape(n_cells, dim), low, span)
        initial_scores = self._run_parallel_plate_assays(initial_batch, assay_fn)
        grid_scores = initial_scores.reshape(self.rows, self.cols)

        # Master laboratory experiment log
        db_X_unit = list(grid_unit.reshape(n_cells, dim))
        db_y = list(initial_scores)

        best_idx = int(np.argmax(initial_scores))
        best_formulation = initial_batch[best_idx].copy()
        best_score = float(initial_scores[best_idx])
        cycle_history = [(0, best_score, float(np.mean(initial_scores)))]

        # Autonomous Closed-Loop Discovery Cycles
        for cycle in range(1, self.n_cycles + 1):
            # 1. Retrain AI surrogate on all cumulative wet-lab data
            self.surrogate.fit(np.array(db_X_unit), np.array(db_y))

            # 2. Each cell proposes candidates from its Von Neumann neighborhood
            #    and uses the AI surrogate to pick the highest-UCB experiment
            next_batch_unit = np.empty((self.rows, self.cols, dim), dtype=float)

            for r in range(self.rows):
                for c in range(self.cols):
                    neighbors = self._von_neumann_neighbors(r, c)
                    n_scores = [grid_scores[nr, nc] for nr, nc in neighbors]
                    best_nr, best_nc = neighbors[int(np.argmax(n_scores))]

                    parent_self = grid_unit[r, c]
                    parent_mate = grid_unit[best_nr, best_nc]

                    # Generate K local candidate offspring
                    alpha_blend = self.rng.uniform(0.2, 0.8, size=(self.surrogate_candidates, 1))
                    offspring = alpha_blend * parent_self + (1.0 - alpha_blend) * parent_mate

                    mut_mask = self.rng.random((self.surrogate_candidates, dim)) < self.mutation_rate
                    noise = self.rng.normal(0.0, self.mutation_scale, size=(self.surrogate_candidates, dim))
                    offspring = np.clip(offspring + mut_mask * noise, 0.0, 1.0)

                    # Screen candidates via AI surrogate acquisition score
                    acq_scores = self.surrogate.acquisition_ucb(offspring)
                    chosen_idx = int(np.argmax(acq_scores))
                    next_batch_unit[r, c] = offspring[chosen_idx]

            # 3. Synthesize and measure the selected batch in parallel
            physical_batch = self._from_unit(next_batch_unit.reshape(n_cells, dim), low, span)
            batch_scores = self._run_parallel_plate_assays(physical_batch, assay_fn)
            batch_scores_grid = batch_scores.reshape(self.rows, self.cols)

            # Log new wet-lab results
            db_X_unit.extend(next_batch_unit.reshape(n_cells, dim))
            db_y.extend(batch_scores)

            # 4. Synchronous cellular elitist replacement
            improved_mask = batch_scores_grid > grid_scores
            grid_unit[improved_mask] = next_batch_unit[improved_mask]
            grid_scores[improved_mask] = batch_scores_grid[improved_mask]

            cycle_best_idx = int(np.argmax(grid_scores))
            curr_best = float(grid_scores.ravel()[cycle_best_idx])
            if curr_best > best_score:
                best_score = curr_best
                best_formulation = self._from_unit(
                    grid_unit.reshape(n_cells, dim)[cycle_best_idx], low, span
                )

            cycle_history.append((cycle, best_score, float(np.mean(grid_scores))))

        return best_formulation, best_score, cycle_history


# =====================================================================
# Example: Closed-Loop Battery Electrolyte Formulation Discovery
# =====================================================================
if __name__ == "__main__":
    param_names = [
        "EC Solvent Fraction",
        "LiPF6 Salt (M)",
        "FEC Additive (wt%)",
        "Annealing Temp (C)",
    ]

    param_bounds = [
        (0.10, 0.90),    # Ethylene Carbonate fraction
        (0.50, 2.50),    # Molarity (M)
        (0.00, 10.00),   # Fluoroethylene carbonate additive (%)
        (25.0, 85.0),    # Thermal conditioning temperature (°C)
    ]

    assay_rng = np.random.default_rng(101)

    def simulated_wetlab_assay(reactor_id, formulation):
        """
        Simulates a high-throughput electrochemical impedance assay measuring
        ionic conductivity (mS/cm) minus high-temperature degradation penalty,
        with realistic sensor noise.
        """
        time.sleep(0.004)  # Simulated parallel robotic dispensing + EIS readout
        ec, salt, fec, temp = formulation

        global_peak = 18.5 * np.exp(
            -(
                ((ec - 0.38) / 0.16) ** 2
                + ((salt - 1.35) / 0.45) ** 2
                + ((fec - 4.80) / 2.20) ** 2
                + ((temp - 52.0) / 14.0) ** 2
            )
        )
        local_trap = 12.8 * np.exp(
            -(
                ((ec - 0.75) / 0.15) ** 2
                + ((salt - 2.10) / 0.40) ** 2
                + ((fec - 1.20) / 1.80) ** 2
                + ((temp - 72.0) / 12.0) ** 2
            )
        )
        degradation_penalty = 0.015 * max(0.0, temp - 65.0) ** 2
        sensor_noise = assay_rng.normal(0.0, 0.15)

        return float(global_peak + local_trap - degradation_penalty + sensor_noise)

    lab_optimizer = ParallelCellularLabDiscovery(
        grid_shape=(6, 6),        # 36 parallel well-plate reactors per cycle
        n_cycles=14,              # 14 autonomous closed-loop iterations
        surrogate_candidates=15,  # AI screens 15 local offspring per reactor
        n_workers=12,             # 12 concurrent hardware/worker channels
        seed=42,
    )

    t0 = time.perf_counter()
    best_recipe, best_conductivity, history = lab_optimizer.discover(
        assay_fn=simulated_wetlab_assay,
        bounds=param_bounds,
    )
    elapsed = time.perf_counter() - t0

    print("=== Closed-Loop Discovery Trajectory ===")
    sample_indices = np.linspace(0, len(history) - 1, 5, dtype=int)
    for idx in sample_indices:
        cycle, best_val, plate_avg = history[idx]
        print(
            f"Cycle {cycle:2d} | Plate Mean: {plate_avg:6.2f} mS/cm "
            f"| Best Discovered: {best_val:6.2f} mS/cm"
        )

    print("\n=== Optimal Discovered Electrolyte Formulation ===")
    for name, val, (low, high) in zip(param_names, best_recipe, param_bounds):
        print(f"{name:<22}: {val:7.3f}  (Range: [{low:.2f}, {high:.2f}])")
    print(f"Measured Conductivity : {best_conductivity:.2f} mS/cm")
    print(f"Total Campaign Time   : {elapsed:.2f} s ({len(history) * 36} parallel assays)")