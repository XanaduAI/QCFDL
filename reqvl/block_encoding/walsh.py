### Mottonen Block Encoding

import numpy as np
import pennylane as qml
import pennylane.estimator as qre

from pennylane.ops.qubit.matrix_ops import _walsh_hadamard_transform


class ResourceWalshBlockEncoding(qre.ResourceOperator):
    r"""Resource class for the ResourceWalshBlockEncoding template."""

    resource_keys = {"walsh_dim", "num_wires", "per_eps_error"}

    def __init__(self, walsh_dim, num_wires=None, per_eps_error=1e-3, wires=None):
        self.walsh_dim = walsh_dim
        self.per_eps_error = per_eps_error
        
        if wires is None:
            if num_wires is None:
                raise ValueError("Must provide one of ``wires`` or ``num_wires``")
            self.num_wires = num_wires
        
        elif num_wires is not None and num_wires != len(wires):
            raise ValueError(f"Expected {num_wires} wires, got {wires}")

        else:
            self.num_wires = len(wires)
        super().__init__(wires=wires)

    @classmethod
    def resource_decomp(cls, walsh_dim, per_eps_error, num_wires):
        r"""Returns a dictionary representing the resources of the operator.
        The keys are the operators and the associated values are the counts."""

        gate_lst = []
        gate_lst.append(qre.GateCount(qre.CNOT.resource_rep(), 4 * walsh_dim))
        gate_lst.append(qre.GateCount(qre.Hadamard.resource_rep(), 2))
        gate_lst.append(qre.GateCount(qre.X.resource_rep(), 2))
        gate_lst.append(qre.GateCount(qre.Z.resource_rep(), 1))
        gate_lst.append(qre.GateCount(qre.S.resource_rep(), 2))

        crz = qre.resource_rep(qre.CRZ, {"precision": per_eps_error})
        gate_lst.append(qre.GateCount(crz, 2*walsh_dim))
        return gate_lst

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "walsh_dim": self.walsh_dim,
            "per_eps_error": self.per_eps_error,
            "num_wires": self.num_wires,
        }

    @classmethod
    def resource_rep(cls, walsh_dim, per_eps_error, num_wires):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "walsh_dim": walsh_dim,
            "per_eps_error": per_eps_error,
            "num_wires": num_wires,
        }
        return qre.CompressedResourceOp(cls, num_wires=num_wires, params=params)


def walsh_block_encoding_resource(state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain Linf-error and resources for WalshBlockEncoding template."""

    prec_error, approx_error = error
    control_wires = list(range(max_splits))
    target_vector = 2 * np.arccos(state_vector)

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(target_vector.shape[0])))

    max_walsh_dim = 2 ** (num_wires)
    walsh_dims = np.geomspace(2, max_walsh_dim, int(np.ceil(np.log2(max_walsh_dim))))

    walsh_dim, walsh_state = 2, _walsh_hadamard_transform(target_vector)
    for walsh_dim in np.round(walsh_dims).astype(int):
        simplified_state = walsh_state.copy()
        simplified_state[:walsh_dim] = 0.0
        inverse_walsh_state = _walsh_hadamard_transform(simplified_state) / max_walsh_dim
        error = np.max(np.abs(inverse_walsh_state - target_vector))

        if error <= approx_error: 
            break


    truncated_state = simplified_state[:walsh_dim]
    if not np.allclose(truncated_state, 0.0):
        truncated_state /= np.linalg.norm(truncated_state)

    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
    per_eps_error = prec_error / np.sqrt(walsh_dim)

    res = qre.estimate(ResourceWalshBlockEncoding, gate_set=gate_set)(
        walsh_dim=int(walsh_dim),  # convert numpy.int to int
        per_eps_error=float(per_eps_error),  # convert numpy.float to float
        num_wires=num_wires,  ## @KetpuntoG double check this is correct number of wires
    )

    if verbose:
        print(
            f"Walsh dim: {walsh_dim} \t| Linf Error: {np.round(error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.gate_counts
