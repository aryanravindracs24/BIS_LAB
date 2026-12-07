#Grey Wolf Optimizer
import numpy as np


class DeliveryRouteGWO:
    """
    Grey Wolf Optimizer (GWO) for Shortest Delivery Route Optimization
    using Random-Key (continuous-to-permutation) encoding.
    """

    def __init__(self, n_wolves=40, max_iter=500, seed=42):
        self.n_wolves = n_wolves    # Population size (grey wolves)
        self.max_iter = max_iter    # Number of iterations
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def decode_route(keys):
        """
        Convert a continuous priority vector of length N into a delivery route
        starting at depot 0, visiting stops 1..N in sorted key order, and
        returning to depot 0.
        """
        stop_order = np.argsort(keys) + 1  # Maps to stop indices 1..N
        return np.concatenate(([0], stop_order, [0]))

    @staticmethod
    def route_distance(route, dist_matrix):
        """Compute total round-trip distance along a closed route."""
        return float(np.sum(dist_matrix[route[:-1], route[1:]]))

    def _evaluate_population(self, positions, dist_matrix):
        """Evaluate fitness (total route distance) for all wolves."""
        fitness = np.empty(len(positions), dtype=float)
        for i, pos in enumerate(positions):
            route = self.decode_route(pos)
            fitness[i] = self.route_distance(route, dist_matrix)
        return fitness

    def _encircle(self, wolf_pos, leader_pos, a):
        """Compute candidate position pulled toward a leading wolf (alpha/beta/delta)."""
        r1 = self.rng.random(len(wolf_pos))
        r2 = self.rng.random(len(wolf_pos))
        A = 2.0 * a * r1 - a
        C = 2.0 * r2
        D = np.abs(C * leader_pos - wolf_pos)
        return leader_pos - A * D

    def optimize(self, dist_matrix):
        """
        Find the shortest delivery route given an (N+1) x (N+1) distance matrix,
        where index 0 is the delivery hub/depot and 1..N are delivery stops.
        """
        dist_matrix = np.asarray(dist_matrix, dtype=float)
        n_nodes = dist_matrix.shape[0]
        dim = n_nodes - 1  # Number of non-depot delivery stops

        # Initialize continuous wolf positions in [0, 1]
        positions = self.rng.random((self.n_wolves, dim))
        fitness = self._evaluate_population(positions, dist_matrix)

        # Rank wolves to identify alpha (best), beta (2nd), and delta (3rd)
        sorted_idx = np.argsort(fitness)
        alpha_pos = positions[sorted_idx[0]].copy()
        alpha_fit = fitness[sorted_idx[0]]

        beta_pos = positions[sorted_idx[1]].copy()
        beta_fit = fitness[sorted_idx[1]]

        delta_pos = positions[sorted_idx[2]].copy()
        delta_fit = fitness[sorted_idx[2]]

        history = [alpha_fit]

        for t in range(self.max_iter):
            # Linearly decrease 'a' from 2.0 down to 0.0
            a = 2.0 * (1.0 - t / max(1, self.max_iter - 1))

            for i in range(self.n_wolves):
                x1 = self._encircle(positions[i], alpha_pos, a)
                x2 = self._encircle(positions[i], beta_pos, a)
                x3 = self._encircle(positions[i], delta_pos, a)

                # Update position and clamp to [0, 1]
                positions[i] = np.clip((x1 + x2 + x3) / 3.0, 0.0, 1.0)

            fitness = self._evaluate_population(positions, dist_matrix)

            for i in range(self.n_wolves):
                f = fitness[i]
                if f < alpha_fit:
                    delta_fit, delta_pos = beta_fit, beta_pos.copy()
                    beta_fit, beta_pos = alpha_fit, alpha_pos.copy()
                    alpha_fit, alpha_pos = f, positions[i].copy()
                elif f < beta_fit:
                    delta_fit, delta_pos = beta_fit, beta_pos.copy()
                    beta_fit, beta_pos = f, positions[i].copy()
                elif f < delta_fit:
                    delta_fit, delta_pos = f, positions[i].copy()

            history.append(alpha_fit)

        best_route = self.decode_route(alpha_pos)
        best_distance = self.route_distance(best_route, dist_matrix)
        return best_route, best_distance, history


# =====================================================================
# Example: Last-Mile Delivery Stops Around Bengaluru
# =====================================================================
if __name__ == "__main__":
    locations = [
        "Hub (MG Road)",
        "Indiranagar",
        "Koramangala",
        "HSR Layout",
        "BTM Layout",
        "Jayanagar",
        "Malleshwaram",
        "Yeshwanthpur",
        "Hebbal",
        "Whitefield",
    ]

    # Approximate coordinates (x, y in km)
    coords_km = np.array([
        [0.0, 0.0],     # 0: Hub (MG Road)
        [4.2, 1.5],     # 1: Indiranagar
        [4.8, -3.6],    # 2: Koramangala
        [6.5, -6.2],    # 3: HSR Layout
        [2.2, -6.5],    # 4: BTM Layout
        [-1.8, -4.8],   # 5: Jayanagar
        [-3.5, 3.8],    # 6: Malleshwaram
        [-5.2, 5.4],    # 7: Yeshwanthpur
        [1.2, 8.8],     # 8: Hebbal
        [13.5, 2.2],    # 9: Whitefield
    ])

    # Pairwise distance matrix (with road-factor multiplier on Euclidean km)
    diff = coords_km[:, np.newaxis, :] - coords_km[np.newaxis, :, :]
    road_factor = 1.25
    distance_matrix = np.linalg.norm(diff, axis=-1) * road_factor

    gwo = DeliveryRouteGWO(n_wolves=50, max_iter=600, seed=42)
    best_route, best_km, _ = gwo.optimize(distance_matrix)

    print("=== Shortest Delivery Route ===")
    route_names = " -> ".join(locations[idx] for idx in best_route)
    print(route_names)
    print(f"Total Distance : {best_km:.2f} km")

    print("\n=== Leg-by-Leg Breakdown ===")
    running_total_km = 0.0
    for step_num, (u, v) in enumerate(zip(best_route[:-1], best_route[1:]), start=1):
        leg_km = distance_matrix[u, v]
        running_total_km += leg_km
        print(
            f"Leg {step_num:2d}: {locations[u]:<16} -> {locations[v]:<16} "
            f"| {leg_km:5.2f} km | Running Total: {running_total_km:5.2f} km"
        )