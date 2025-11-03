import numpy as np
import pennylane as qml
import pennylane.estimator as qre

from .mottonen import ResourceMottonen
from .qrom import ResourceQROMStatePreparation


def fsl_resource_circuit(fourier_coeffs, num_fourier, num_wires, aux_info):
    """Fourier Loader Circuit for computing resources: (this uses resource operators)"""
    num_prec_wires = len(aux_info["registers"]["prec_wires"])
    num_work_wires = max(0, aux_info["max_wires"] - num_wires - num_prec_wires)

    if num_work_wires > 0:
        ResourceQROMStatePreparation(
            num_state_qubits=int(np.ceil(np.log2(len(fourier_coeffs)))),
            num_precision_wires=num_prec_wires,
            num_work_wires=num_work_wires,
            positive_and_real=aux_info["positive_and_real"],
        )
    else:
        num_rotations = max(len(fourier_coeffs) - 1, 1)
        ResourceMottonen(
            num_wires=int(np.ceil(np.log2(len(fourier_coeffs)))),
            num_rotations=num_rotations,
            per_eps_error=aux_info["prec_error"] / np.sqrt(num_rotations),
        )
    for wire in range(num_wires - num_fourier):
        qre.CNOT(wires=[num_wires - num_fourier, wire])

    qre.QFT(num_wires)
    return qml.state()


def fourier_loader_resource(
    state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False
):
    """Obtain L2-error and resources for FSL template."""

    prec_error, approx_error = error
    control_wires = list(range(max_splits))

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    max_four_dim = 2 ** (num_wires)
    four_dims = np.geomspace(2, max_four_dim, int(np.ceil(np.log2(max_four_dim))))

    four_dim, fft_state = 2, np.fft.fft(state_vector)
    for four_dim in np.round(four_dims).astype(int):
        simplified_state = fft_state.copy()
        simplified_state[four_dim // 2 : -four_dim // 2] = 0.0
        error = np.linalg.norm(np.fft.ifft(simplified_state) - state_vector, ord=2)
        if error <= approx_error:
            break

    num_fourier = int(np.round(np.log2(four_dim)))
    truncated_state = np.concatenate(
        [simplified_state[: four_dim // 2], simplified_state[-four_dim // 2 :]]
    )
    truncated_state /= np.linalg.norm(truncated_state)

    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
    prec_wires = int(np.log2(np.pi * np.sqrt(four_dim - 1) / prec_error))

    aux_info = {
        "registers": qml.registers(
            {
                "state_wires": num_wires,
                "prec_wires": prec_wires,
            }
        ),
        "max_wires": max_wires,
        "prec_error": prec_error,
        "positive_and_real": np.all(np.isreal(truncated_state)) and np.all(truncated_state >= 0.0),
    }

    res = qre.estimate(fsl_resource_circuit, gate_set=gate_set)(
        truncated_state, num_fourier, num_wires, aux_info
    )

    if verbose:
        print(
            f"Fourier dim: 2^{num_fourier} \t| L2 Error: {np.round(error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.gate_counts

    # res_wires = qml.registers({"work_wires": 1, "prec_wires": 20, "phase_gradient_wires":20, "state_wires": num_wires})

    # fft_state = np.fft.fft(state_vector)
    # for four_dim in np.round(four_dims).astype(int):
    #     simplified_state = fft_state.copy()
    #     simplified_state[four_dim // 2: -four_dim//2] = 0.0
    #     flag, error = eval_approx_vec(np.fft.ifft(simplified_state), state_vector)

    #     num_fourier = int(np.round(np.log2(four_dim)))
    #     truncated_state = np.concatenate([simplified_state[:four_dim // 2], simplified_state[-four_dim // 2:]])
    #     truncated_state /= np.linalg.norm(truncated_state)

    #     resources = re.estimate_resources(fsl_resource_circuit)(truncated_state, num_fourier, num_wires, res_wires)
    #     print(f"Fourier dim: 2^{num_fourier} \t| L2 Error: {np.round(error, 6)} \t| Resources: " + str(resources).replace('\n', '\t'))

    #     if flag:
    #         return error
