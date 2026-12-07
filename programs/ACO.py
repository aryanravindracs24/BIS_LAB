#Ant Colony Optimization
import numpy as np

class AntColonyBusRouting:
    def __init__(self, distance_matrix, num_ants=10, num_iterations=100,
                 alpha=1.0, beta=2.0, rho=0.1, q0=0.9):
        self.distance_matrix = np.array(distance_matrix)
        self.num_stops = len(distance_matrix)
        self.num_ants = num_ants
        self.num_iterations = num_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho

        self.pheromones = np.ones((self.num_stops, self.num_stops)) * 0.1

        with np.errstate(divide='ignore'):
            self.eta = 1.0 / self.distance_matrix
            np.fill_diagonal(self.eta, 0)

    def _select_next_stop(self, current_stop, unvisited):
        pheromone_values = self.pheromones[current_stop, unvisited] ** self.alpha
        heuristic_values = self.eta[current_stop, unvisited] ** self.beta

        probabilities = pheromone_values * heuristic_values
        total = np.sum(probabilities)

        if total == 0 or np.isnan(total):
            return np.random.choice(unvisited)

        probabilities /= total
        return np.random.choice(unvisited, p=probabilities)

    def _construct_solution(self):
        start_stop = 0
        route = [start_stop]
        unvisited = list(range(1, self.num_stops))

        current_stop = start_stop
        while unvisited:
            next_stop = self._select_next_stop(current_stop, unvisited)
            route.append(next_stop)
            unvisited.remove(next_stop)
            current_stop = next_stop

        route.append(start_stop)
        return route

    def _calculate_route_distance(self, route):
        total_distance = 0.0
        for i in range(len(route) - 1):
            total_distance += self.distance_matrix[route[i]][route[i+1]]
        return total_distance

    def run(self):
        best_route = None
        best_distance = float('inf')

        for iteration in range(self.num_iterations):
            solutions = []

            for ant in range(self.num_ants):
                route = self._construct_solution()
                distance = self._calculate_route_distance(route)
                solutions.append((route, distance))

                if distance < best_distance:
                    best_distance = distance
                    best_route = route

            self.pheromones *= (1.0 - self.rho)

            for route, distance in solutions:
                pheromone_deposit = 1.0 / distance
                for i in range(len(route) - 1):
                    from_stop = route[i]
                    to_stop = route[i+1]
                    self.pheromones[from_stop][to_stop] += pheromone_deposit
                    self.pheromones[to_stop][from_stop] += pheromone_deposit

        return best_route, best_distance


if __name__ == "__main__":
    dist_matrix = [
        [0,  4,  2,  9,  5],
        [4,  0,  6,  7,  8],
        [2,  6,  0,  3,  1],
        [9,  7,  3,  0,  4],
        [5,  8,  1,  4,  0]
    ]

    stop_names = {
        0: "Central Depot",
        1: "MG Road Station",
        2: "Tech Park",
        3: "Airport Bus Stand",
        4: "City Center Mall"
    }

    aco = AntColonyBusRouting(
        distance_matrix=dist_matrix,
        num_ants=8,
        num_iterations=50,
        alpha=1.0,
        beta=2.0,
        rho=0.1
    )

    best_route, total_distance = aco.run()

    print("--- Optimized Bus Route ---")
    readable_route = " -> ".join([stop_names[i] for i in best_route])
    print(f"Route sequence:\n{readable_route}")
    print(f"\nTotal Route Distance: {total_distance:.2f} km")