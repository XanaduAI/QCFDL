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

def sos_resource(state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain L2-error and resources for SOS template"""


    prec_error, approx_error = error
    control_wires = list(range(max_splits))

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    num_nonzeros = np.nonzero(state_vector)[0].shape[0]

    total_slaters = int(np.ceil(np.log2(num_nonzeros)))
    total_indices = np.arange(1, total_slaters + 1)
    sorted_indices = np.argsort(np.abs(state_vector))

    for sparse_index in reversed(total_indices):
        truncated_state = state_vector.copy()
        truncated_state[sorted_indices[:2 ** sparse_index]] = 0.0

        error = np.linalg.norm(truncated_state - state_vector, ord=2)
        #print(error, sparse_index, approx_error, sparse_index, 2 ** sparse_index,error <= approx_error)
        if error <= approx_error:
            break

    if error > approx_error:
        sparse_index = total_indices[-1]

    num_rotations = np.sqrt(max(2 ** sparse_index - 1, 1))
    num_prec_wires = int(np.log2(np.pi * num_rotations / prec_error))

    wf_creal = np.real_if_close(truncated_state, tol=1000)
    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
    num_work_wires = max(0, max_wires - num_wires - num_prec_wires)


    res = qre.estimate(ResourceQROMStatePreparation, gate_set=gate_set, tight_wires_budget=False, zeroed_wires=num_work_wires)(
        num_state_qubits=int(sparse_index),  ## @KetpuntoG had to change tight_wires_budget to False because more qubits
        num_precision_wires=num_prec_wires,  ## were being requested than provided by `num_work_wires`
        positive_and_real=np.all(np.isreal(wf_creal)) and np.all(wf_creal >= 0.0),
        num_work_wires=num_work_wires
    )

    if verbose:
        print(
            f"Sparse index: 2^{sparse_index} \t| L2 Error: {np.round(error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.gate_counts

    # resources = re.estimate_resources(re.ResourceSumOfSlatersStatePrep)(
    #     num_wires, num_slaters=sparse_index
    # )
    # flag, error = eval_approx_vec(truncated_state, state_vector)

    # print(
    #     f"Sparse index: 2 ** {sparse_index} \t | L2 Error: {np.round(error, 5)}\t"
    #     f" | Resources: " + str(resources).replace('\n', '\t'))

    # if flag:
    #     return error

