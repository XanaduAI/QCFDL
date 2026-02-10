import itertools as it

import numpy as np
from pennylane import math as pmath
import pennylane.estimator as qre

from state_prep import (
    fourier_loader_resource,
    mps_resource,
    sos_resource,
    mottonen_resource,
    qrom_prep_resource,
)

from block_encoding import (
    qsp_block_encoding_resource,
    walsh_block_encoding_resource,
    mottonen_block_encoding_resource,
    qrom_block_encoding_resource,
)

STATE_PREP_METHODS = {
    "Fourier Serier Loader": fourier_loader_resource,
    "Matrix Product State": mps_resource,
    "Sum of Slaters": sos_resource,
    "Mottonen State Prep": mottonen_resource,
    "QROM State Prep": qrom_prep_resource,
}

BLOCK_ENCODING_METHODS = {
    "QSP Block Encoding": qsp_block_encoding_resource,
    "Walsh Block Encoding": walsh_block_encoding_resource,
    "Mottonen Block Encoding": mottonen_block_encoding_resource,
    "QROM Block Encoding": qrom_block_encoding_resource,
}


def compute_resources(
    amplitudes: np.ndarray,
    error: float | tuple[float, float] = 1e-3,
    max_wires: int = None,
    prob_type: str = "state_prep",
    verbose: bool = False,
):
    """Compute the resources required to load the state vector into the quantum computer.

    Args:
        amplitudes (np.ndarray | sp.sparse.csr_array): The state vector to load.
        error (float | tuple[float, float]): The error tolerance.
        max_wires (int): The maximum number of wires, where extra wires can be used as work wires.
        prob_type (str): The type of problem to be solved.
            Available options are "state_prep" and "block_encoding".
        verbose (bool): Whether to print the verbose output.
    """

    num_wires = int(np.ceil(np.log2(pmath.shape(amplitudes)[0])))

    if num_wires > max_wires:
        raise ValueError(
            "The number of wires is greater than the maximum number of wires, "
            f"num_wires: {num_wires} > max_num_wires: {max_wires}"
        )

    if not isinstance(error, tuple):
        error = (error / 2, error / 2)

    match prob_type:
        case "state_prep":
            candidate_methods = STATE_PREP_METHODS
        case "block_encoding":
            candidate_methods = BLOCK_ENCODING_METHODS
        case _:
            raise ValueError(f"Invalid problem type: {prob_type}")

    if max_wires == num_wires:
        if verbose:
            print("Ignoring QROM as available work wires are zero.")
        del candidate_methods["QROM State Prep"]

    resources_results = []
    for name, method in candidate_methods.items():
        print(f"Method: {name} \n")
        resources_results.append(
            method(
                amplitudes,
                error=error,
                num_wires=num_wires,
                max_wires=max_wires,
                verbose=verbose,
            )

        )

        if not verbose:
            print(f"Resources: {resources_results[-1]}")

        print("--" * 20)

    return resources_results


def compute_split_resources(
    amplitudes: np.ndarray,
    methods: list[str],
    error: float | tuple[float, float] = 1e-3,
    max_wires: int = None,
    max_splits: int = 0,
    verbose: bool = False,
):
    """Compute the resources required to load the state vector into the quantum computer with splitting.

    Args:
        amplitudes (np.ndarray | sp.sparse.csr_array): The state vector to load.
        methods (list[str]): The methods to use. Available options for state prep are
            `"Fourier Serier Loader"`, `"Matrix Product State"`, `"Sum of Slaters"`,
            `"Mottonen State Prep"`, and `"QROM State Prep"`.
        error (float | tuple[float, float]): The error tolerance.
        max_wires (int): The maximum number of wires, where extra wires can be used as work wires.
        max_splits (int): The maximum number of splits to use.
        verbose (bool): Whether to print the verbose output.
    """

    num_wires = int(np.ceil(np.log2(pmath.shape(amplitudes)[0])))

    if num_wires > max_wires:
        raise ValueError(
            "The number of wires is greater than the maximum number of wires, "
            f"num_wires: {num_wires} > max_num_wires: {max_wires}"
        )

    if not isinstance(error, tuple):
        error = (error / 2, error / 2)

    assert all(method in STATE_PREP_METHODS for method in methods), "Invalid methods provided."

    candidate_methods = {method: STATE_PREP_METHODS[method] for method in methods}

    if max_wires == num_wires:
        if verbose:
            print("Ignoring QROM as available work wires are zero.")
        del candidate_methods["QROM State Prep"]

    resources_results = []
    for split in range(max_splits + 1):
        print(f"Computing resources for {split} split" + "s" * (split > 1) + "... \n")

        split_results = []
        for name, method in candidate_methods.items():
            print(f"Method: {name}")
            split_results.append(
                method(
                    amplitudes,
                    error=error,
                    num_wires=num_wires,
                    max_wires=max_wires,
                    num_splits=split,
                    verbose=False,
                )
            )

        print("--" * 20, "\n")
        resources_results.append(split_results)

    res_results = dict()
    for perm_split in it.product(range(len(methods)), repeat = 2 ** max_splits):

        key = tuple(methods[pidx] for pidx in perm_split)
        if all(x == perm_split[0] for x in perm_split):
            key = (key[0],)

        result_index, branches = [], [list(perm_split)]
        if all(x == branches[0][0] for x in branches[0]) and all(np.allclose(branch, branch[0]) for branch in branches):
            result_index.append([0, branches[0][0]])
            res_results[key] = [resources_results[i][j] for (i, j) in result_index]

        if not result_index:
            branches = np.array_split(branches[0], 2)
            bindices = [[0, 1]]

            for level in range(1, max_splits + 1):

                new_branches, new_bindices = [], []
                for bix, branch in enumerate(branches):
                    if all(x == branch[0] for x in branch):
                        result_index.append([level, int(branch[0]), bindices[level-1][bix]])
                    
                    else:
                        new_branches.extend(np.array_split(branch, 2))

                        bindx1 = 2 * bindices[level-1][bix]
                        bindx2 = 2 * max(bindx1, 1)
                        new_bindices.extend(list(range(bindx1, bindx2)))

                bindices.append(new_bindices)
                branches = new_branches

            res_results[key] = [resources_results[i][j][k] for (i, j, k) in result_index]

        if verbose:
            print(key, "\t|")
            print(res_results[key], "\n")
            print("--" * 20, "\n")

    return res_results



def load_state_vector_resources(
    state_vector, target_error=1e-8, max_splits=3, max_num_wires=2, opt_param="t_gates"
):
    """
    Load the state vector into the quantum computer with the minimum number of resources.
    """

    num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    candidate_methods = [
        fsl_error_and_resource,
        mps_error_and_resource,
        qrom_error_and_resource,
        sos_error_and_resource,
    ]

    min_methods, min_errors = "", np.inf
    for split in range(max_splits):
        state_vectors = np.array_split(state_vector, 2**split)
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


from time import time

if __name__ == "__main__":
    state_vector = np.random.RandomState(32).normal(loc=0, scale=1, size=int(2 ** 20))
    state_vector = state_vector / np.linalg.norm(state_vector)

    print("Computing resources for state preparation... \n")
    time0 = time()
    compute_resources(state_vector, max_wires=50, verbose=True, prob_type="state_prep")
    time1 = time()
    # compute_split_resources(state_vector, methods=["Fourier Serier Loader", "Matrix Product State", "Sum of Slaters"], max_wires=12, max_splits=2, verbose=True)
    # min_methods, min_errors = load_state_vector_resources(state_vector, max_splits=3, max_num_wires=2, opt_param="t_gates")
    # print(min_methods, min_errors)
    print("Total time for state preparation:", time1 - time0, "\n")

    print("Computing resources for block encoding... \n")
    time2 = time()
    compute_resources(state_vector, max_wires=50, verbose=True, prob_type="block_encoding")
    time3 = time()
    print("Total time for block encoding:", time3 - time2)
