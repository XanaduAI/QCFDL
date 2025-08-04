from functools import reduce

import numpy as np
import pennylane.labs.resource_estimation as re

from wf_utils import eval_approx_vec

def qrom_error_and_resource(state_vector, split=0):
    """Obtain L2-error and resources for QROMStatePreparation template"""

    num_state_wires = int(np.ceil(np.log2(state_vector.shape[0])))
    control_wires = list(range(split))
    precision_wires = 16
    num_work_wires = 1

    for num_precision_wires in range(1, precision_wires + 1):
        resources = re.estimate_resources(re.ResourceQROMStatePreparation)(
            num_state_wires, num_precision_wires
        )
        truncated_state = np.round(state_vector, num_precision_wires)
        flag, error = eval_approx_vec(truncated_state, state_vector)

        print(
            f"Precision Wires: {num_precision_wires} \t | L2 Error: {np.round(error, 5)}\t"
            f" | Resources: " + str(resources).replace('\n', '\t'))

        if flag:
            return error
