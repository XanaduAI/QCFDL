### Mottonen Block Encoding

import numpy as np
import pennylane as qml
import pennylane.labs.resource_estimation as re

from pennylane.ops.qubit.matrix_ops import _walsh_hadamard_transform


class ResourceWalshBlockEncoding(re.ResourceOperator):
    r"""Resource class for the ResourceWalshBlockEncoding template."""

    resource_keys = {"num_state_wires", "per_eps_error"}

    def __init__(self, num_state_wires, per_eps_error=1e-3, wires=None):
        self.num_state_wires = num_state_wires
        self.per_eps_error = per_eps_error
        super().__init__(wires=wires)

    @classmethod
    def default_resource_decomp(cls, num_state_wires, per_eps_error, **kwargs):
        r"""Returns a dictionary representing the resources of the operator.
        The keys are the operators and the associated values are the counts."""

        gate_lst = []
        gate_lst.append(re.GateCount(re.ResourceToffoli.resource_rep(), 4 * num_state_wires))
        gate_lst.append(re.GateCount(re.ResourceHadamard.resource_rep(), 2))
        gate_lst.append(re.GateCount(re.ResourceX.resource_rep(), 2))
        gate_lst.append(re.GateCount(re.ResourceZ.resource_rep(), 1))
        gate_lst.append(re.GateCount(re.ResourceS.resource_rep(), 2))

        crz = re.resource_rep(re.ResourceCRZ, {"eps": per_eps_error})
        gate_lst.append(re.GateCount(crz, 2))
        return gate_lst

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "num_state_wires": self.num_state_wires,
            "per_eps_error": self.per_eps_error,
        }

    @classmethod
    def resource_rep(cls, num_state_wires, per_eps_error):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "num_state_wires": num_state_wires,
            "per_eps_error": per_eps_error,
        }
        return re.CompressedResourceOp(cls, params)


def walsh_block_encoding_resource(state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain Linf-error and resources for WalshBlockEncoding template."""

    prec_error, approx_error = error
    control_wires = list(range(max_splits))

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    max_walsh_dim = 2 ** (num_wires)
    walsh_dims = np.geomspace(2, max_walsh_dim, int(np.ceil(np.log2(max_walsh_dim))))

    walsh_dim, walsh_state = 2, _walsh_hadamard_transform(state_vector)
    for walsh_dim in np.round(walsh_dims).astype(int):
        simplified_state = walsh_state.copy()
        simplified_state[:walsh_dim] = 0.0
        inverse_walsh_state = _walsh_hadamard_transform(simplified_state) / max_walsh_dim
        error = np.linalg.norm(inverse_walsh_state - state_vector, ord="inf")
        if error <= approx_error:
            break

    num_walsh = int(np.round(np.log2(walsh_dim)))
    truncated_state = simplified_state[:walsh_dim]
    truncated_state /= np.linalg.norm(truncated_state)

    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
    per_eps_error = prec_error / np.sqrt(walsh_dim)

    res = re.estimate_resources(ResourceWalshBlockEncoding, gate_set=gate_set)(
        num_state_wires=num_walsh, per_eps_error=per_eps_error
    )

    if verbose:
        print(
            f"Walsh dim: 2^{num_walsh} \t| Linf Error: {np.round(error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.clean_gate_counts
