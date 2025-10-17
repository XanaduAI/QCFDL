from functools import reduce

import numpy as np
import pennylane.estimator as qre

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

def mps_resource(state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain L2-error and resources for MPSPrep"""
    prec_error, approx_error = error
    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    max_bond_dim = 2 ** (num_wires - 1)
    bond_dims = np.geomspace(2, max_bond_dim, int(np.ceil(np.log2(max_bond_dim))))

    chi = bond_dims[0]
    for bond_dim in bond_dims:
        wires = tuple(range(num_wires))
        num_work_wires = int(np.ceil(np.log2(bond_dim)))
        work_wires = tuple(f"w_{i}" for i in range(num_work_wires))
        mps = mps_right_canonical(state_vector, int(np.round(bond_dim)))
        mps_state_vec = reduce(
            lambda acc, x: np.tensordot(acc, x, axes=([-1], [0])), mps
        ).reshape(-1)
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



## @KetpuntoG This template is identical to the one currently in PL, just in the old UI
##            I am just going to use the one in PennyLane for now. (~.pennylane.estimator.MPSPrep)

# class ResourceMPSPrep(qre.ResourceOperator):
#     r"""Resource class for the MPSPrep template.

#     Args:
#         mps (list[TensorLike]):  list of arrays of rank-3 and rank-2 tensors representing an MPS state
#             as a product of site matrices. See the usage details section for more information.
#         wires (Sequence[int]): wires that the template acts on. It should match the number of MPS tensors.
#         work_wires (Sequence[int]): list of extra qubits needed in the decomposition. If the maximum dimension
#             of the MPS tensors is :math:`2^k`, then :math:`k` ``work_wires`` will be needed. If no ``work_wires`` are given,
#             this operator can only be executed on the ``lightning.tensor`` device. Default is ``None``.
#         right_canonicalize (bool): indicates whether a conversion to right-canonical form should be performed to the MPS.
#             Default is ``False``.

#     Resource Parameters:
#         * num_wires (int): number of qubits corresponding to the state preparation register
#         * num_work_wires (int): number of additional qubits matching the bond dimension of the MPS.

#     Resources:
#         The resources for MPSPrep are according to the decomposition, which uses generic :class:`~.QubitUnitary`.
#         The decomposition is based on the routine described in `Fomichev et al. (2024) <https://arxiv.org/pdf/2310.18410>`_.

#     .. seealso:: :class:`~.MPSPrep`

#     **Example**

#     The resources for this operation are computed using:

#     >>> re.ResourceMPSPrep.resources(num_wires=5, num_work_wires=2)
#     defaultdict(<class 'int'>, {QubitUnitary(2): 2, QubitUnitary(3): 3})
#     """

#     def __init__(self, num_mps_matrices, max_bond_dim, precision=None, wires=None):
#         self.num_wires = num_mps_matrices
#         self.max_bond_dim = max_bond_dim
#         self.precision = precision
#         super().__init__(wires=wires)

#     @classmethod
#     def resource_decomp(
#         num_wires,
#         max_bond_dim,
#         precision=None,
#     ):
#         r"""Returns a dictionary representing the resources of the operator. The
#         keys are the operators and the associated values are the counts.

#         Args:
#             num_wires (int): number of qubits corresponding to the state preparation register
#             num_work_wires (int): number of additional qubits matching the bond dimension of the MPS.

#         Resources:
#         The resources for MPSPrep are according to the decomposition, which uses generic :class:`~.QubitUnitary`.
#         The decomposition is based on the routine described in `Fomichev et al. (2024) <https://arxiv.org/pdf/2310.18410>`_.
#         """
#         num_work_wires = int(np.ceil(np.log2(max_bond_dim)))
#         log2_chi = min(num_work_wires, int(np.ceil(num_wires / 2)))

#         gate_lst = [qre.Allocate(num_work_wires)]

#         for index in range(1, num_wires + 1):
#             qubit_unitary_wires = min(index + 1, log2_chi + 1, (num_wires - index) + 2)
#             qubit_unitary = qre.QubitUnitary.resource_rep(num_wires=qubit_unitary_wires, precision=precision)
#             gate_lst.append(qre.GateCount(qubit_unitary))

#         gate_lst.append(qre.Deallocate(num_work_wires))
#         return gate_lst

#     @property
#     def resource_params(self) -> dict:
#         r"""Returns a dictionary containing the minimal information needed to compute the resources.

#         Returns:
#             dict: A dictionary containing the resource parameters:
#                 * num_wires (int): number of qubits corresponding to the state preparation register
#                 * num_work_wires (int): number of additional qubits matching the bond dimension of the MPS.
#         """
#         return {"num_wires": self.num_wires, "max_bond_dim": self.max_bond_dim, "precision": self.precision}

#     @classmethod
#     def resource_rep(cls, num_wires, max_bond_dim, precision=None) -> re.CompressedResourceOp:
#         r"""Returns a compressed representation containing only the parameters of
#         the Operator that are needed to compute a resource estimation.

#         Args:
#             num_wires (int): number of qubits corresponding to the state preparation register
#             num_work_wires (int): number of additional qubits matching the bond dimension of the MPS.

#         Returns:
#             CompressedResourceOp: the operator in a compressed representation
#         """
#         params = {"num_wires": num_wires, "max_bond_dim": max_bond_dim, "precision": precision}
#         return re.CompressedResourceOp(cls, params)

#     @classmethod
#     def tracking_name(cls, num_wires, max_bond_dim, precision=None) -> str:
#         return f"MPSPrep({num_wires}, {max_bond_dim}, {precision})"



# def mps_error_and_resource(state_vector, split=0):
#     """Obtain L2-error and resources for MPSPrep"""
#     num_wires = int(np.ceil(np.log2(state_vector.shape[0])))
#     max_bond_dim = 2 ** (num_wires - 1)
#     bond_dims = np.geomspace(2, max_bond_dim, int(np.ceil(np.log2(max_bond_dim))))
#     control_wires = list(range(split))

#     for bond_dim in bond_dims:
#         wires = tuple(range(num_wires))
#         num_work_wires = int(np.ceil(np.log2(bond_dim)))
#         work_wires = tuple(f"w_{i}" for i in range(num_work_wires))
#         mps = mps_right_canonical(state_vector, int(np.round(bond_dim)))
#         mps_state_vec = reduce(
#             lambda acc, x: np.tensordot(acc, x, axes=([-1], [0])), mps
#         ).reshape(-1)
#         flag, error = eval_approx_vec(mps_state_vec, state_vector)
#         resources = re.estimate_resources(re.ResourceMPSPrep)(len(mps), int(np.round(bond_dim)))
#         print(
#             f"Bond dim: 2^{int(np.round(np.log2(bond_dim)))} \t | L2 Error: {np.round(error, 5)}\t"
#             f" | Resources: " + str(resources).replace('\n', '\t'))

#         if flag:
#             return error
