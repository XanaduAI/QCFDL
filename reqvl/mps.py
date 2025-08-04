from functools import reduce

import numpy as np
import pennylane.labs.resource_estimation as re

from wf_utils import eval_approx_vec


## Helper function for generating MPS from state vector:
def mps_right_canonical(state, max_bond_dim):
    """Convert a state vector into a right-canonical MPS.

    Parameters:
        state (array): 1D state vector of dimension 2^L.
        max_bond_dim (int): Maximum bond dimension.

    Returns:
        list of array: MPS tensors in right-canonical form.
    """
    d, L = 2, int(np.log2(len(state)))
    psi = state.reshape([d] * L)
    psi_rev = np.transpose(psi, axes=range(L)[::-1])

    mps_rev, current, left_dim = [], psi_rev.copy(), 1
    for _ in range(L - 1):
        current = current.reshape(left_dim * d, -1)
        U, S, Vh = np.linalg.svd(current, full_matrices=False)
        chi = min(len(S), max_bond_dim)
        U, S, Vh = U[:, :chi], S[:chi], Vh[:chi, :]
        mps_rev.append(U.reshape(left_dim, d, chi))
        left_dim, current = chi, np.dot(np.diag(S), Vh)

    mps_rev.append(current.reshape(left_dim, d, 1))
    mps = [np.transpose(A, axes=(2, 1, 0)) for A in mps_rev[::-1]]
    mps[0], mps[-1] = mps[0][0], mps[-1][:, :, 0]

    return mps

def mps_error_and_resource(state_vector, split=0):
    """Obtain L2-error and resources for MPSPrep"""
    num_wires = int(np.ceil(np.log2(state_vector.shape[0])))
    max_bond_dim = 2 ** (num_wires - 1)
    bond_dims = np.geomspace(2, max_bond_dim, int(np.ceil(np.log2(max_bond_dim))))
    control_wires = list(range(split))

    for bond_dim in bond_dims:
        wires = tuple(range(num_wires))
        num_work_wires = int(np.ceil(np.log2(bond_dim)))
        work_wires = tuple(f"w_{i}" for i in range(num_work_wires))
        mps = mps_right_canonical(state_vector, int(np.round(bond_dim)))
        mps_state_vec = reduce(
            lambda acc, x: np.tensordot(acc, x, axes=([-1], [0])), mps
        ).reshape(-1)
        flag, error = eval_approx_vec(mps_state_vec, state_vector)
        resources = re.estimate_resources(re.ResourceMPSPrep)(len(mps), int(np.round(bond_dim)))
        print(
            f"Bond dim: 2^{int(np.round(np.log2(bond_dim)))} \t | L2 Error: {np.round(error, 5)}\t"
            f" | Resources: " + str(resources).replace('\n', '\t'))

        if flag:
            return error
