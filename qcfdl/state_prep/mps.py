from functools import reduce

import numpy as np
import pennylane.estimator as qre

from qcfdl.wf_utils import eval_approx_vec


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


def mps_resource(
    state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False
):
    """Obtain L2-error and resources for MPSPrep"""
    prec_error, approx_error = error
    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    max_bond_dim = 2 ** (num_wires - 1)
    bond_dims = np.geomspace(2, max_bond_dim, int(np.ceil(np.log2(max_bond_dim))))

    chi = bond_dims[0]
    for bond_dim in bond_dims:
        num_work_wires = int(np.ceil(np.log2(bond_dim)))
        mps = mps_right_canonical(state_vector, int(np.round(bond_dim)))
        mps_state_vec = reduce(lambda acc, x: np.tensordot(acc, x, axes=([-1], [0])), mps).reshape(
            -1
        )
        error = np.linalg.norm(mps_state_vec - state_vector, ord=2)
        if error <= approx_error:
            chi = int(np.round(bond_dim))
            break

    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
    per_eps_error = 2 * prec_error / (chi * np.sqrt(num_wires))

    res = qre.estimate(qre.MPSPrep, gate_set=gate_set)(
        num_mps_matrices=num_wires,
        max_bond_dim=chi,
        precision=per_eps_error,
    )

    if verbose:
        print(
            f"Bond dim: 2^{int(np.round(np.log2(chi)))} \t| L2 Error: {np.round(error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.gate_counts
