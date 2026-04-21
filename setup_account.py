from qiskit_ibm_runtime import QiskitRuntimeService

QiskitRuntimeService.save_account(
   token="uowM0dTHjPMQWNQkwPZnxU_B-2fp2mODfuaZs1uByB-1",
   channel="ibm_quantum_platform",
   overwrite=True,
   set_as_default=True)
print("Conta salva com sucesso!")