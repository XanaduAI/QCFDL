import numpy as np
import pennylane.labs.resource_estimation as re

from fsl import fsl_error_and_resource
from mps import mps_error_and_resource
from sparse import sos_error_and_resource
from exact import qrom_error_and_resource

def load_state_vector_resources(state_vector, target_error=1e-8, max_splits=3, max_num_wires=2, opt_param="t_gates"):
    """
    Load the state vector into the quantum computer with the minimum number of resources.
    """

    num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    candidate_methods = [fsl_error_and_resource, mps_error_and_resource, sos_error_and_resource, ]
    
    
    min_methods, min_errors = "", np.inf
    for split in range(max_splits):
        state_vectors = np.array_split(state_vector, 2 ** split)
        print(len(state_vectors))
        min_method, min_error = [], []
        for state in state_vectors:
            method_errors = [method(state) or np.inf for method in candidate_methods]
            print(method_errors, candidate_methods[np.argmin(method_errors)])
            min_method.append(candidate_methods[np.argmin(method_errors)])
            min_error.append(np.min(method_errors))
            #print(min_method, min_error)

        #print(min_method, min_error)
        if np.sum(min_error) < min_errors:
            min_errors = np.sum(min_error)
            min_methods = min_method


        print("\n ------------------------------ \n")
        print(f"Split: {split} \t | Min Error: {min_errors} \t | Min Methods: {min_method}")
        print("\n ------------------------------ \n")

    return min_methods, min_errors

if __name__ == "__main__":
    state_vector = np.random.normal(loc=0, scale=1, size=1024)

    min_methods, min_errors = load_state_vector_resources(state_vector, max_splits=3, max_num_wires=2, opt_param="t_gates")
    #print(min_methods, min_errors)
