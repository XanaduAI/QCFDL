import numpy as np
import pennylane as qml
import pennylane.labs.resource_estimation as re

from wf_utils import eval_approx_vec

# Attach internal optimal resource computation methods for computation
#re.ResourceQROM._resource_decomp = re.ResourceQROM.resources_via_ui_opt
#re.ResourceQFT._resource_decomp = re.ResourceQFT.resources_via_phase_gradient

def fsl_resource_circuit(fourier_coeffs, num_fourier, num_wires, res_wires):
    """Fourier Loader Circuit for computing resources: (this uses resource operators)"""
    re.ResourceQROMStatePreparation(
        int(np.ceil(np.log2(len(fourier_coeffs)))), 2 ** len(res_wires["prec_wires"]), len(res_wires["work_wires"])
    )
    for wire in range(num_wires - num_fourier):
        re.ResourceCNOT(wires = [num_wires - num_fourier, wire])
    re.ResourceQFT(num_wires)
    return qml.state()

def fsl_error_and_resource(state_vector, split=0):
    """Obtain L2-error and resources for MPSPrep"""

    num_wires = int(np.ceil(np.log2(state_vector.shape[0])))
    max_four_dim = 2 ** (num_wires)
    four_dims = np.geomspace(2, max_four_dim, int(np.ceil(np.log2(max_four_dim))))
    control_wires = list(range(split))
    res_wires = qml.registers({"work_wires": 1, "prec_wires": 20, "phase_gradient_wires":20, "state_wires": num_wires})

    fft_state = np.fft.fft(state_vector)
    for four_dim in np.round(four_dims).astype(int):
        simplified_state = fft_state.copy()
        simplified_state[four_dim // 2: -four_dim//2] = 0.0
        flag, error = eval_approx_vec(np.fft.ifft(simplified_state), state_vector)

        num_fourier = int(np.round(np.log2(four_dim)))
        truncated_state = np.concatenate([simplified_state[:four_dim // 2], simplified_state[-four_dim // 2:]])
        truncated_state /= np.linalg.norm(truncated_state)

        resources = re.estimate_resources(fsl_resource_circuit)(truncated_state, num_fourier, num_wires, res_wires)
        print(f"Fourier dim: 2^{num_fourier} \t| L2 Error: {np.round(error, 6)} \t| Resources: " + str(resources).replace('\n', '\t'))

        if flag:
            return error

