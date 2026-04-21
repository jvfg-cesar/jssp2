import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jssp import get_jss_bqm
from utils import *
from Tests.test_manager import *
from tests import tests

from qiskit_ibm_runtime import SamplerV2 as Sampler, SamplerV2

from qiskit_optimization.converters import QuadraticProgramToQubo

from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization.algorithms import MinimumEigenOptimizer

from jssp import get_jss_bqm

from utils import fix_output, export_gantt_diagram, plot_and_save_cost_function_graph

import matplotlib.pyplot as plt

import matplotlib
matplotlib.use('Agg')

test_ids = get_test_ids() # Define which tests to execute in the tests_to_execute.txt file

for test_id in test_ids:

    jobs = tests[test_id]["jobs"]
    machine_downtimes = tests[test_id]["machine_downtimes"]
    timespan = tests[test_id]["timespan"]

    test_result_dir = f"Results/{test_id}"
    os.makedirs(test_result_dir, exist_ok=True)

    with open(f"{test_result_dir}/inputs.txt", "w") as text_file:
        text_file.write(f"Jobs:\n{str(jobs)}\n")
        text_file.write(f"\nMachine_downtimes: {machine_downtimes}\n")
        text_file.write(f"\nTimespan:\n{timespan}\n")

    try:
        qp = get_jss_bqm(jobs, machine_downtimes, timespan)
        print(qp.prettyprint())

        qubo = QuadraticProgramToQubo().convert(qp)

        print(qubo.prettyprint())

        """ Defining callback function to save intermediate results """

        iteration_list = []
        cost_function_value_list = []

        def callback(iter, params, mean, std):
            iteration_list.append(iter)
            cost_function_value_list.append(mean)

        """ Solving the problem using QAOA """


        optimizer = COBYLA()
        sampler = Sampler(None)

        qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=1, callback=callback)
        qaoa_optimizer = MinimumEigenOptimizer(min_eigen_solver=qaoa)
        qaoa_result = qaoa_optimizer.solve(qubo)

        with open(f"{test_result_dir}/output.txt", "w") as text_file:
            text_file.write(qaoa_result.prettyprint())
            text_file.write(f"\nTotal execution time (seconds): {qaoa_result.min_eigen_solver_result.optimizer_time:.2f}")

        data = fix_output(qaoa_result, jobs)
        data.to_csv(f'{test_result_dir}/solution.csv', index=False)
        #pipexport_gantt_diagram(f"Gantt-Chart", f"{test_result_dir}/solution.csv", test_result_dir)
        #plot_and_save_cost_function_graph(iteration_list, cost_function_value_list, f"{test_result_dir}/qaoa_cost_function.png")

        print(test_id + ": Results saved")

    except Exception as e:
        print(test_id + ": Failed to get results")
        print(e)

