# Importações necessárias APENAS para simulação local
from qiskit_aer import AerSimulator
from qiskit.circuit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# Bell Circuit
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

# Inicialize o simulador local
aer_sim = AerSimulator()

# Transpile o circuito para o simulador
# Isso otimiza o circuito para a arquitetura do backend (neste caso, o simulador)
pm = generate_preset_pass_manager(backend=aer_sim, optimization_level=1)
isa_qc = pm.run(qc)

# 4. Execute o circuito diretamente no simulador e obtenha os resultados
# Adicionamos 'shots' para definir quantas vezes o circuito é executado
result = aer_sim.run(isa_qc, shots=1024).result()

# 5. Obtenha e imprima as contagens
counts = result.get_counts()
print("Execução Local com AerSimulator")
print("Circuito original:")
print(qc)
print("\nContagens de resultado (shots=1024):")
print(counts)