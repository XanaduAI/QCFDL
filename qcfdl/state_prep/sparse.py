from functools import reduce

import numpy as np
import pennylane.estimator as qre

from .qrom import ResourceQROMStatePreparation


class ResourceSumOfSlatersStatePrep(qre.ResourceOperator):
    r"""Resource class for preparing states using the Sum of Slaters method"""

    resource_keys = {"num_wires", "num_slaters"}

    def __init__(self, num_wires, num_slaters, wires=None):
        self.num_wires = num_wires
        self.num_slaters = num_slaters
        super().__init__(wires=wires)

    @property
    def resource_params(self):
        return {
            "num_wires": self.num_wires,
            "num_slaters": self.num_slaters,
        }

    @classmethod
    def resource_rep(cls, num_wires, num_slaters):
        return qre.CompressedResourceOp(
            cls,
            num_wires,
            {
                "num_wires": num_wires,
                "num_slaters": num_slaters,
            },
        )

    @staticmethod
    def sos_toffoli_cost(D):
        return np.ceil((2 * np.log2(D) - 2) * D + 2 ** (np.log2(D) + 1) + D)

    @staticmethod
    def sos_qubit_cost(D):
        return np.ceil(5 * np.log2(D) - 3)

    @classmethod
    def default_resource_decomp(cls, num_wires, num_slaters):
        toffoli = qre.Toffoli.resource_rep()
        aux_wires = cls.sos_qubit_cost(num_slaters)
        num_toffolis = cls.sos_toffoli_cost(num_slaters)

        gate_lst = [
            qre.Allocate(aux_wires),
            qre.GateCount(toffoli, num_toffolis),
            qre.Deallocate(aux_wires),
        ]
        return gate_lst


def sos_resource(
    state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, num_splits=0, verbose=False
):
    """Obtain L2-error and resources for SOS template"""

    prec_error, approx_error = error

    split_dims = np.linspace(0, len(state_vector), 2**num_splits + 1).astype(int)

    resource_counts = []
    for split in range(len(split_dims) - 1):

        split_state_vector = state_vector[split_dims[split] : split_dims[split + 1]]

        if num_wires is None:
            num_wires = int(np.ceil(np.log2(len(split_state_vector))))

        num_nonzeros = np.nonzero(split_state_vector)[0].shape[0]

        total_slaters = int(np.ceil(np.log2(num_nonzeros)))
        total_indices = np.arange(1, total_slaters + 1)
        sorted_indices = np.argsort(np.abs(split_state_vector))

        for sparse_index in reversed(total_indices):
            truncated_state = split_state_vector.copy()
            truncated_state[sorted_indices[: 2**sparse_index]] = 0.0

            error = np.linalg.norm(truncated_state - split_state_vector, ord=2)
            if error <= approx_error:
                break

        if error > approx_error:
            sparse_index = total_indices[-1]

        num_rotations = np.sqrt(max(2**sparse_index - 1, 1))
        num_prec_wires = int(np.log2(np.pi * num_rotations / prec_error))

        wf_creal = np.real_if_close(truncated_state, tol=1000)
        gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
        num_work_wires = max(0, max_wires - num_wires - num_prec_wires - num_splits)

        qrom_state_prep = ResourceQROMStatePreparation(
            num_state_qubits=int(sparse_index),
            num_precision_wires=num_prec_wires,
            num_work_wires=num_work_wires,
            positive_and_real=np.all(np.isreal(wf_creal)) and np.all(wf_creal >= 0.0),
        )

        if num_splits == 0:
            res = qre.estimate(
                qrom_state_prep,
                gate_set=gate_set,
                tight_wires_budget=False,
                zeroed_wires=num_work_wires,
            )
        else:
            res = qre.estimate(
                qre.Controlled(
                    qrom_state_prep,
                    num_ctrl_wires=num_splits,
                    num_zero_ctrl=bin(split)[2:].zfill(num_splits).count("0"),
                ),
                gate_set=gate_set,
                tight_wires_budget=False,
                zeroed_wires=num_work_wires,
            )

        resource_counts.append(res.gate_counts)

        if verbose:
            print(
                f"Sparse index: 2^{sparse_index} \t| L2 Error: {np.round(error, 6)} \t| \n"
                f"Resources: " + str(res)
            )

    return resource_counts[0] if len(resource_counts) == 1 else resource_counts
