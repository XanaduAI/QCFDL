import numpy as np
import pennylane as qml
import pennylane.estimator as qre

from .mottonen import ResourceMottonen
from .qrom import ResourceQROMStatePreparation


def fsl_resource_circuit(fourier_coeffs, num_fourier, num_wires, aux_info):
    """Fourier Loader Circuit for computing resources: (this uses resource operators)"""
    num_prec_wires = len(aux_info["registers"]["prec_wires"])
    num_ctrl_wires = len(aux_info["registers"].get("ctrl_wires", []))
    num_zero_ctrl_wires = aux_info["zero_ctrl_wires"]
    num_work_wires = max(0, aux_info["max_wires"] - num_wires - num_prec_wires - num_ctrl_wires)
    print(num_ctrl_wires, num_zero_ctrl_wires, num_work_wires, num_prec_wires)

    if num_ctrl_wires == 0:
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

    else:
        if num_work_wires > 0:
            qre.Controlled(
                ResourceQROMStatePreparation(
                    num_state_qubits=int(np.ceil(np.log2(len(fourier_coeffs)))),
                    num_precision_wires=num_prec_wires,
                    num_work_wires=num_work_wires,
                    positive_and_real=aux_info["positive_and_real"],
                ),
                num_ctrl_wires=num_ctrl_wires,
                num_zero_ctrl=num_zero_ctrl_wires,
            )
        else:
            num_rotations = max(len(fourier_coeffs) - 1, 1)
            qre.Controlled(
                ResourceMottonen(
                    num_wires=int(np.ceil(np.log2(len(fourier_coeffs)))),
                    num_rotations=num_rotations,
                    per_eps_error=aux_info["prec_error"] / np.sqrt(num_rotations),
                ),
                num_ctrl_wires=num_ctrl_wires,
                num_zero_ctrl=num_zero_ctrl_wires,
            )
        for wire in range(num_wires - num_fourier):
            qre.Controlled(
                qre.CNOT(wires=[num_wires - num_fourier, wire]),
                num_ctrl_wires=num_ctrl_wires,
                num_zero_ctrl=num_zero_ctrl_wires,
            )

        qre.Controlled(
            qre.QFT(num_wires),
            num_ctrl_wires=num_ctrl_wires,
            num_zero_ctrl=num_zero_ctrl_wires,
        )

    return qml.state()


def fourier_loader_resource(
    state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, num_splits=0, verbose=False
):
    """Obtain L2-error and resources for FSL template."""

    prec_error, approx_error = error

    split_dims = np.linspace(0, len(state_vector), 2**num_splits + 1).astype(int)

    resource_counts = []
    for split in range(len(split_dims) - 1):

        split_state_vector = state_vector[split_dims[split] : split_dims[split + 1]]

        if num_wires is None:
            num_wires = int(np.ceil(np.log2(len(split_state_vector))))

        max_four_dim = 2 ** (num_wires)
        four_dims = np.geomspace(2, max_four_dim, int(np.ceil(np.log2(max_four_dim))))

        four_dim, fft_state = 2, np.fft.fft(split_state_vector)
        for four_dim in np.round(four_dims).astype(int):
            simplified_state = fft_state.copy()
            simplified_state[four_dim // 2 : -four_dim // 2] = 0.0
            error = np.linalg.norm(np.fft.ifft(simplified_state) - split_state_vector, ord=2)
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
                {"state_wires": num_wires, "prec_wires": prec_wires}
                | ({"ctrl_wires": num_splits} if num_splits > 0 else {}),
            ),
            "max_wires": max_wires,
            "prec_error": prec_error,
            "zero_ctrl_wires": bin(split)[2:].zfill(num_splits).count("0"),
            "positive_and_real": np.all(np.isreal(truncated_state))
            and np.all(truncated_state >= 0.0),
        }

        res = qre.estimate(fsl_resource_circuit, gate_set=gate_set)(
            truncated_state, num_fourier, num_wires, aux_info
        )

        resource_counts.append(res.gate_counts)

        if verbose:
            print(
                f"Fourier dim: 2^{num_fourier} \t| L2 Error: {np.round(error, 6)} \t| \n"
                f"Resources: " + str(res)
            )

    return resource_counts[0] if len(resource_counts) == 1 else resource_counts
