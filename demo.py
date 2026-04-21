# DEPRECATED
from qiskit.primitives import Sampler
# DEPRECATED

from qiskit_optimization.converters import QuadraticProgramToQubo

# DEPRECATED
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
# DEPRECATED

from qiskit_optimization.algorithms import MinimumEigenOptimizer

from jssp import get_jss_bqm

from utils import fix_output, export_gantt_diagram, plot_and_save_cost_function_graph

import matplotlib.pyplot as plt

"""# Test Instance """

# Problem Definition
# (machines, equipments, duration)
Jobs = {
    "job_1": [([1], [1], 1)],
    "job_2": [([1], [1], 1)],
    "job_3": [([1], [1], 1)]
}

machine_downtimes = {}

max_time = 3

with open("Results/input.txt", "w") as text_file:
    text_file.write(f"Jobs = {str(Jobs)}")
    text_file.write(f"\nTimespan: {max_time}\n")
    text_file.write(f"Machine_downtimes: {machine_downtimes}")

"""Generating JSS BQM"""

qp = get_jss_bqm(Jobs, machine_downtimes, max_time)
print(qp.prettyprint())

""" Generating QUBO"""

qubo = QuadraticProgramToQubo().convert(qp)

"""# Solving the problem using QAOA"""

""" Defining callback function to save intermediate results """

iteration_list = []
cost_function_value_list = []


def my_callback(iter, params, mean, std):
    iteration_list.append(iter)
    cost_function_value_list.append(mean)


optimizer = COBYLA()
sampler = Sampler()

qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=1, callback=my_callback)
qaoa_optimizer = MinimumEigenOptimizer(min_eigen_solver=qaoa)

qaoa_result = qaoa_optimizer.solve(qubo)

""" Exporting the results"""

with open("Results/output.txt", "w") as text_file:
    text_file.write(qaoa_result.prettyprint())
    text_file.write(f"\nTempo total de execução (segundos): {qaoa_result.min_eigen_solver_result.optimizer_time:.2f}")

data = fix_output(qaoa_result, Jobs)

jobs_dict = {
    "job_1": 0,
    "job_2": 0,
    "job_3": 0,
    "job_4": 0,
    "job_5": 0,
}

try:
    data.to_csv('Results/solution.csv', index=False)
    print("{:<{}}".format("[SUCCESS]", 10) + "Solution saved into solution.csv")
except Exception as e:
    print("{:<{}}".format("[FAIL]", 10) + "Could not save solution into a csv file")

export_gantt_diagram("Gantt-chart", "Results/solution.csv")

plot_and_save_cost_function_graph(iteration_list, cost_function_value_list)