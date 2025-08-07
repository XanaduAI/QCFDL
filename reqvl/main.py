import numpy as np
from pennylane import math as pmath
import pennylane.labs.resource_estimation as re

from fsl import fourier_loader_resource
from mps import mps_resource
from sparse import sos_resource
from mottonen import mottonen_resource
from qrom import qrom_prep_resource


METHODS = {
    "Fourier Serier Loader": fourier_loader_resource,
    "Matrix Product State": mps_resource,
    "Sum of Slaters": sos_resource,
    "Mottonen State Prep": mottonen_resource,
    "QROM State Prep": qrom_prep_resource
}

def compute_resources(
        state_vector, error: float | tuple[float, float]=1e-3,  max_wires: int = None, max_splits: int=0, verbose: bool=False
    ):
    """Compute the resources required to load the state vector into the quantum computer.

    Args:
        state_vector (np.ndarray | sp.sparse.csr_array): The state vector to load.
        error (float | tuple[float, float]): The error tolerance.
        max_wires (int): The maximum number of wires, where extra wires can be used as work wires.
        max_splits (int): The maximum number of splits to use.
        verbose (bool): Whether to print the verbose output.
    """

    num_wires = int(np.ceil(np.log2(pmath.shape(state_vector)[0])))

    if num_wires > max_wires:
        raise ValueError(
            "The number of wires is greater than the maximum number of wires, "
            f"num_wires: {num_wires} > max_num_wires: {max_wires}"
        )

    if not isinstance(error, tuple):
        error = (error / 2, error / 2)

    candidate_methods = METHODS

    if max_wires == num_wires:
        if verbose:
            print("Ignoring QROM as available work wires are zero.")
        del candidate_methods["QROM State Prep"]

    resources_results = []
    for name, method in candidate_methods.items():
        print(f"Method: {name} \n")
        
        resources_results.append(
            method(state_vector,
                   error=error,
                   num_wires=num_wires,
                   max_wires=max_wires,
                   max_splits=max_splits,
                   verbose=verbose
            )
        )

        if not verbose:
            print(f"Resources: {resources_results[-1]}")

        print("--" * 20)

        

    return resources_results



def load_state_vector_resources(state_vector, target_error=1e-8, max_splits=3, max_num_wires=2, opt_param="t_gates"):
    """
    Load the state vector into the quantum computer with the minimum number of resources.
    """

    num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    candidate_methods = [
        fsl_error_and_resource,
        mps_error_and_resource,
        qrom_error_and_resource,
        sos_error_and_resource
    ]
    
    min_methods, min_errors = "", np.inf
    for split in range(max_splits):
        state_vectors = np.array_split(state_vector, 2 ** split)
        min_method, min_error = [], []
        for state in state_vectors:
            method_errors = [method(state, split=split) or np.inf for method in candidate_methods]
            print(method_errors, candidate_methods[np.argmin(method_errors)])
            min_method.append(candidate_methods[np.argmin(method_errors)])
            min_error.append(np.min(method_errors))

        if np.sum(min_error) < min_errors:
            min_errors = np.sum(min_error)
            min_methods = min_method


        print("\n ------------------------------ \n")
        print(f"Split: {split} \t | Min Error: {min_errors} \t | Min Methods: {min_method}")
        print("\n ------------------------------ \n")

    return min_methods, min_errors

if __name__ == "__main__":
    state_vector = np.random.normal(loc=0, scale=1, size=1024)
    compute_resources(state_vector, max_wires=12, verbose=True)

    #min_methods, min_errors = load_state_vector_resources(state_vector, max_splits=3, max_num_wires=2, opt_param="t_gates")
    #print(min_methods, min_errors)
