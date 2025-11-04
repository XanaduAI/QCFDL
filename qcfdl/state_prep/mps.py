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
    state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, num_splits=0, verbose=False
):
    """Obtain L2-error and resources for MPSPrep"""
    prec_error, approx_error = error

    split_dims = np.linspace(0, len(state_vector), 2**num_splits + 1).astype(int)

    resource_counts = []
    for split in range(len(split_dims) - 1):

        split_state_vector = state_vector[split_dims[split] : split_dims[split + 1]]

        if num_wires is None:
            num_wires = int(np.ceil(np.log2(len(split_state_vector))))

        max_bond_dim = 2 ** (num_wires - 1)
        bond_dims = np.geomspace(2, max_bond_dim, int(np.ceil(np.log2(max_bond_dim))))

        chi = bond_dims[0]
        for bond_dim in bond_dims:
            # num_work_wires = int(np.ceil(np.log2(bond_dim)))
            mps = mps_right_canonical(split_state_vector, int(np.round(bond_dim)))
            mps_state_vec = reduce(
                lambda acc, x: np.tensordot(acc, x, axes=([-1], [0])), mps
            ).reshape(-1)
            error = np.linalg.norm(mps_state_vec - split_state_vector, ord=2)
            if error <= approx_error:
                chi = int(np.round(bond_dim))
                break

        gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
        per_eps_error = 2 * prec_error / (chi * np.sqrt(num_wires))

        mps_prep = qre.MPSPrep(num_wires, max_bond_dim=chi, precision=per_eps_error)

        if num_splits == 0:
            res = qre.estimate(mps_prep, gate_set=gate_set)
        else:
            res = qre.estimate(
                qre.Controlled(
                    mps_prep,
                    num_ctrl_wires=num_splits,
                    num_zero_ctrl=bin(split)[2:].zfill(num_splits).count("0"),
                ),
                gate_set=gate_set,
            )

        resource_counts.append(res.gate_counts)

        if verbose:
            print(
                f"Bond dim: 2^{int(np.round(np.log2(chi)))} \t| L2 Error: {np.round(error, 6)} \t| \n"
                f"Resources: " + str(res)
            )

    return resource_counts[0] if len(resource_counts) == 1 else resource_counts
