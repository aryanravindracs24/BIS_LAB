#PSO
import random
import numpy as np

TARGET_MOISTURE = 60
CURRENT_MOISTURE = 35
MAX_IRRIGATION = 50

NUM_PARTICLES = 20
MAX_ITERATIONS = 30

W = 0.7
C1 = 1.5
C2 = 1.5

def fitness(irrigation):

    new_moisture = CURRENT_MOISTURE + irrigation

    moisture_error = (new_moisture - TARGET_MOISTURE) ** 2

    water_penalty = 0.1 * irrigation ** 2

    return moisture_error + water_penalty
positions = np.random.uniform(
    0,
    MAX_IRRIGATION,
    NUM_PARTICLES
)
velocities = np.random.uniform(
    -5,
    5,
    NUM_PARTICLES
)
pbest_positions = positions.copy()

pbest_values = np.array([
    fitness(x) for x in positions
])

gbest_index = np.argmin(pbest_values)

gbest_position = pbest_positions[gbest_index]

gbest_value = pbest_values[gbest_index]

best_history = []

for iteration in range(MAX_ITERATIONS):
    for i in range(NUM_PARTICLES):

        current_fitness = fitness(positions[i])
        if current_fitness < pbest_values[i]:

            pbest_values[i] = current_fitness
            pbest_positions[i] = positions[i]

        if current_fitness < gbest_value:

            gbest_value = current_fitness
            gbest_position = positions[i]

    for i in range(NUM_PARTICLES):

        r1 = random.random()
        r2 = random.random()
        velocities[i] = (
            W * velocities[i]
            + C1 * r1 *
            (pbest_positions[i] - positions[i])
            + C2 * r2 *
            (gbest_position - positions[i])
        )
        positions[i] = positions[i] + velocities[i]
        positions[i] = np.clip(
            positions[i],
            0,
            MAX_IRRIGATION
        )
    best_history.append(gbest_value)
    if iteration == 0 or (iteration + 1) % 5 == 0:

        print(
            f"Iteration {iteration + 1:2d} | "
            f"Best Irrigation = {gbest_position:.2f} mm | "
            f"Best Fitness = {gbest_value:.4f}"
        )
optimal_irrigation = gbest_position

final_moisture = (
    CURRENT_MOISTURE + optimal_irrigation
)
print("\nFINAL RESULT:")
print(
    "Current Soil Moisture :",
    CURRENT_MOISTURE,
    "%"
)
print(
    "Target Soil Moisture :",
    TARGET_MOISTURE,
    "%"
)
print(
    "Optimal Irrigation :",
    round(optimal_irrigation, 2),
    "mm"
)
print(
    "Expected Soil Moisture:",
    round(final_moisture, 2),
    "%"
)