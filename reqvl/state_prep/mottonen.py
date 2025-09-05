### Mottonen State Preparation

from collections import defaultdict
from functools import reduce

import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_rule import list_decomps
import pennylane.labs.resource_estimation as re


class ResourceMottonen(re.ResourceOperator):
    r"""Resource class for the ResourceMottonen template."""

    resource_keys = {"num_rotations", "per_eps_error"}

    def __init__(self, num_rotations, per_eps_error=1e-3, wires=None):
        # Overriding the default init method to allow for CompactState as an input.
        self.num_rotations = num_rotations
        self.per_eps_error = per_eps_error
        super().__init__(wires=wires)

    @classmethod
    def default_resource_decomp(
        cls,
        num_rotations,
        per_eps_error,
        **kwargs,
    ):
        r"""Returns a dictionary representing the resources of the operator. The
        keys are the operators and the associated values are the counts."""
        n, t = num_rotations, round(1.149 * np.log2(1 / per_eps_error) + 9.2)

        G = re.ResourceGlobalPhase.resource_rep()
        T = re.ResourceT.resource_rep()
        H = re.ResourceHadamard.resource_rep()
        S = re.ResourceS.resource_rep()
        C = re.ResourceCNOT.resource_rep()

        gate_counts = []
        gate_counts.append(re.GateCount(G, 1))
        gate_counts.append(re.GateCount(T, 2 * n * t))
        gate_counts.append(re.GateCount(H, 2 * n))
        gate_counts.append(re.GateCount(S, 4 * n))
        gate_counts.append(re.GateCount(C, 2 * (n - 1)))

        return gate_counts

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "num_rotations": self.num_rotations,
            "per_eps_error": self.per_eps_error,
        }

    @classmethod
    def resource_rep(cls, num_rotations, per_eps_error):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "num_rotations": num_rotations,
            "per_eps_error": per_eps_error,
        }
        return re.CompressedResourceOp(cls, params)


# def _mottonen_resources(num_rotations, per_eps_error):
#     n, t = num_rotations, round(1.149 * np.log2(1 / per_eps_error) + 9.2)
#     return {qml.GlobalPhase: 1, qml.T: 2*n*t, qml.H: 2 * n, qml.S: 4 * n, qml.CNOT: 2 * (n - 1)}

# mottonen_decomp = qml.register_resources(
#     _mottonen_resources, qml.MottonenStatePreparation.compute_decomposition
# )
# qml.add_decomps(qml.MottonenStatePreparation, mottonen_decomp)

def mottonen_resource(state_vector, error=(1e-3, 0.0), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain L2-error and resources for MottonenStatePreparation template"""

    prec_error, _ = error
    control_wires = list(range(max_splits))

    num_rotations = max(len(state_vector) - 1, 1)
    per_eps_error = prec_error / np.sqrt(num_rotations) # TODO: check this
    # res = list_decomps(qml.MottonenStatePreparation)[-1].compute_resources(
    #     num_rotations=num_rotations, per_eps_error=per_eps_error
    # )

    res = re.estimate_resources(ResourceMottonen)(num_rotations, per_eps_error)

    if verbose:
        print(
            f"Num rotations: {num_rotations} \t| Error/Rotation: {np.round(per_eps_error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.clean_gate_counts
