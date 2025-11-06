### Mottonen State Preparation

from collections import defaultdict
from functools import reduce

import numpy as np
import pennylane as qml
import pennylane.estimator as qre


class ResourceMottonen(qre.ResourceOperator):
    r"""Resource class for the ResourceMottonen template."""

    resource_keys = {"num_rotations", "num_wires", "per_eps_error"}

    def __init__(self, num_rotations, num_wires=None, per_eps_error=1e-3, wires=None):
        # Overriding the default init method to allow for CompactState as an input.
        self.num_rotations = num_rotations
        self.per_eps_error = per_eps_error

        if wires is None:
            if num_wires is None:
                raise (ValueError, "Must provide one of ``wires`` or ``num_wires``")
            self.num_wires = num_wires

        elif num_wires is not None and num_wires != len(wires):
            raise (ValueError, f"Expected {num_wires} wires, got {wires}")

        else:
            self.num_wires = len(wires)
        super().__init__(wires=wires)

    @classmethod
    def resource_decomp(
        cls,
        num_rotations,
        num_wires,
        per_eps_error,
    ):
        r"""Returns a dictionary representing the resources of the operator. The
        keys are the operators and the associated values are the counts."""
        n, t = num_rotations, round(1.149 * np.log2(1 / per_eps_error) + 9.2)

        G = qre.GlobalPhase.resource_rep()
        T = qre.T.resource_rep()
        H = qre.Hadamard.resource_rep()
        S = qre.S.resource_rep()
        C = qre.CNOT.resource_rep()

        gate_counts = []
        gate_counts.append(qre.GateCount(G, 1))
        gate_counts.append(qre.GateCount(T, 2 * n * t))
        gate_counts.append(qre.GateCount(H, 2 * n))
        gate_counts.append(qre.GateCount(S, 4 * n))
        gate_counts.append(qre.GateCount(C, 2 * (n - 1)))

        return gate_counts

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "num_rotations": self.num_rotations,
            "num_wires": self.num_wires,
            "per_eps_error": self.per_eps_error,
        }

    @classmethod
    def resource_rep(cls, num_rotations, num_wires, per_eps_error):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "num_rotations": num_rotations,
            "num_wires": num_wires,
            "per_eps_error": per_eps_error,
        }
        return qre.CompressedResourceOp(cls, num_wires=num_wires, params=params)


def mottonen_resource(
    state_vector, error=(1e-3, 0.0), num_wires=None, max_wires=None, num_splits=0, verbose=False
):
    """Obtain L2-error and resources for MottonenStatePreparation template"""

    prec_error, _ = error
    split_dims = np.linspace(0, len(state_vector), 2**num_splits + 1).astype(int)

    resource_counts = []
    for split in range(len(split_dims) - 1):

        split_state_vector = state_vector[split_dims[split] : split_dims[split + 1]]

        num_rotations = max(len(split_state_vector) - 1, 1)
        per_eps_error = prec_error / np.sqrt(num_rotations)

        num_op_wires = int(np.log2(len(split_state_vector)))
        resource_mottonen = ResourceMottonen(
            num_rotations=num_rotations, per_eps_error=per_eps_error, num_wires=num_op_wires
        )

        gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
        if num_splits == 0:
            res = qre.estimate(resource_mottonen, gate_set=gate_set)
        else:
            res = qre.estimate(
                qre.Controlled(
                    resource_mottonen,
                    num_ctrl_wires=num_splits,
                    num_zero_ctrl=bin(split)[2:].zfill(num_splits).count("0"),
                ),
                gate_set=gate_set,
            )

        resource_counts.append(res.gate_counts)

        if verbose:
            print(
                f"Num rotations: {num_rotations} \t| Error/Rotation: {np.round(per_eps_error, 6)} \t| \n"
                f"Resources: " + str(res)
            )

    return resource_counts[0] if len(resource_counts) == 1 else resource_counts
