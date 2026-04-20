# optimization/bear_optimization.py
import numpy as np

class BearOptimization:
    def __init__(self, population_size=5, iterations=10):
        self.population_size = population_size
        self.iterations = iterations

    def fitness(self, solution):
        # Example: minimize loss (dummy)
        return np.sum(solution**2)

    def optimize(self, dim):
        population = np.random.randn(self.population_size, dim)
        best_solution = population[0]

        for i in range(self.iterations):
            for j in range(self.population_size):
                fitness_val = self.fitness(population[j])

                if fitness_val < self.fitness(best_solution):
                    best_solution = population[j]

                # Bear movement (exploration + exploitation)
                step = np.random.randn(dim) * 0.1
                population[j] = population[j] + step

        return best_solution