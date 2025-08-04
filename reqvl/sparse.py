from functools import reduce

import numpy as np
import pennylane.labs.resource_estimation as re

from wf_utils import eval_approx_vec

def sos_error_and_resource(state_vector, split=0):
    """Obtain L2-error and resources for SOS template"""

    num_wires = int(np.ceil(np.log2(state_vector.shape[0])))
    num_nonzeros = np.nonzero(state_vector)[0].shape[0]
    control_wires = list(range(split))

    total_slaters = int(np.ceil(np.log2(num_nonzeros)))
    total_indices = np.arange(1, total_slaters + 1)
    sorted_indices = np.argsort(np.abs(state_vector))

    for sparse_index in total_indices:
        truncated_state = state_vector.copy()
        truncated_state[sorted_indices[:2 ** sparse_index]] = 0.0

        resources = re.estimate_resources(re.ResourceSumOfSlatersStatePrep)(
            num_wires, num_slaters=sparse_index
        )
        flag, error = eval_approx_vec(truncated_state, state_vector)

        print(
            f"Sparse index: 2 ** {sparse_index} \t | L2 Error: {np.round(error, 5)}\t"
            f" | Resources: " + str(resources).replace('\n', '\t'))

        if flag:
            return error

