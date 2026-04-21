import traceback
import pandas as pd

from qiskit_ibm_runtime import QiskitRuntimeService, Batch, Session
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import Sampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_optimization.converters import QuadraticProgramToQubo

from qiskit_optimization.minimum_eigensolvers import (
    QAOA,
    NumPyMinimumEigensolver,
    NumPyMinimumEigensolverResult,
    VQE,
)
from qiskit_optimization.optimizers import COBYLA
from qiskit_optimization.algorithms import MinimumEigenOptimizer

from jssp import get_jss_bqm

from utils import fix_output, export_gantt_diagram, plot_and_save_cost_function_graph


"""# Test Instance """

# Problem Definition
# (machines, equipments, duration)

Jobs = {"job_1": [([1], [], 1)], "job_2": [([2], [], 1)], "job_3": [([3], [], 1)]}


machine_downtimes = {}

max_time = 1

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


# SOLUTION 1: Using AerSimulator with Aer's Sampler
print("Using AER Simulator...")
aer_sim = AerSimulator()

# Use qiskit_aer's Sampler primitive
sampler = Sampler()

# SOLUTION 2: For IBM Backend (uncomment to use)
"""
print("Using IBM Backend...")
service = QiskitRuntimeService()
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=10)
# For IBM backends, use the runtime Sampler
from qiskit_ibm_runtime import Sampler as RuntimeSampler
sampler = RuntimeSampler(backend=backend)
"""

# Optimizer configuration
optimizer = COBYLA(maxiter=100)

# QAOA configuration - NO pass_manager needed with V1 Sampler
qaoa_solver = QAOA(sampler=sampler, optimizer=optimizer, reps=1, callback=my_callback)

qaoa_optimizer = MinimumEigenOptimizer(min_eigen_solver=qaoa_solver)

print("Starting QAOA optimization...")
try:
    qaoa_result = qaoa_optimizer.solve(qubo)
    print("QAOA optimization completed successfully!")

    """ Exporting the results"""
    print("Saving results to output.txt...")
    try:
        with open("Results/output.txt", "w") as text_file:
            text_file.write(qaoa_result.prettyprint())
            text_file.write(
                f"\nTempo total de execução (segundos): {qaoa_result.min_eigen_solver_result.optimizer_time:.2f}"
            )
        print("Results saved successfully!")
    except Exception as e:
        print(f"Error saving results: {e}")

    print("Processing output data...")
    try:
        data = fix_output(qaoa_result, Jobs)
        print("Data processed successfully!")
    except Exception as e:
        print(f"Error in fix_output function: {e}")
        traceback.print_exc()
        raise e

    jobs_dict = {
        "job_1": 0,
        "job_2": 0,
        "job_3": 0,
        "job_4": 0,
        "job_5": 0,
    }

    print("Saving data to CSV...")
    try:
        data.to_csv("Results/solution.csv", index=False)
        print("{:<{}}".format("[SUCCESS]", 10) + "Solution saved into solution.csv")
    except Exception as e:
        print("{:<{}}".format("[FAIL]", 10) + "Could not save solution into a csv file")
        print(f"CSV Error: {e}")
        traceback.print_exc()

    print("Generating Gantt diagram...")
    try:
        export_gantt_diagram("Gantt-chart", "Results/solution.csv")
        print("Gantt diagram generated successfully!")
    except Exception as e:
        print(f"Error generating Gantt diagram: {e}")
        traceback.print_exc()

    print("Plotting cost function graph...")
    try:
        plot_and_save_cost_function_graph(iteration_list, cost_function_value_list)
        pd.DataFrame(
            {
                "iteracao": iteration_list,
                "custo": cost_function_value_list,
            }
        ).to_csv("Results/convergencia.csv", index=False)
        print("Cost function graph generated successfully!")
    except Exception as e:
        print(f"Error plotting cost function: {e}")
        traceback.print_exc()

except Exception as e:
    print(f"Error during QAOA execution: {e}")
    traceback.print_exc()
    print("Consider using a classical solver as fallback:")

    try:
        # Fallback para solver clássico
        print("Starting classical solver fallback...")
        numpy_solver = NumPyMinimumEigensolver()
        numpy_optimizer = MinimumEigenOptimizer(min_eigen_solver=numpy_solver)
        classical_result = numpy_optimizer.solve(qubo)
        print("Classical solver completed successfully!")

        with open("Results/output_classical.txt", "w") as text_file:
            text_file.write("Classical solution (fallback):\n")
            text_file.write(classical_result.prettyprint())

        # Tentar processar a solução clássica também
        try:
            print("Processing classical solution...")
            classical_data = fix_output(classical_result, Jobs)
            classical_data.to_csv("Results/solution_classical.csv", index=False)
            export_gantt_diagram(
                "Gantt-chart-classical", "Results/solution_classical.csv"
            )
            print("Classical solution processed and saved!")
        except Exception as classical_e:
            print(f"Error processing classical solution: {classical_e}")
            traceback.print_exc()

    except Exception as fallback_e:
        print(f"Error in classical fallback: {fallback_e}")
        traceback.print_exc()

print("Script execution completed.")
