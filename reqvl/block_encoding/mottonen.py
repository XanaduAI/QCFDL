### Mottonen Block Encoding

import numpy as np
import pennylane.labs.resource_estimation as re


class ResourceMottonenBlockEncoding(re.ResourceOperator):
    r"""Resource class for the ResourceMottonenBlockEncoding template."""

    resource_keys = {"num_ctrls", "per_eps_error"}

    def __init__(self, num_ctrls, per_eps_error=1e-3, wires=None):
        self.num_ctrls = num_ctrls
        self.per_eps_error = per_eps_error
        super().__init__(wires=wires)

    @classmethod
    def default_resource_decomp(cls, num_ctrls, per_eps_error, **kwargs):
        r"""Returns a dictionary representing the resources of the operator. The
        keys are the operators and the associated values are the counts."""

        n = num_ctrls
        n_2 = 2 ** n

        ry = re.resource_rep(re.ResourceRY, {"eps": per_eps_error})
        gate_lst = [re.GateCount(ry, n_2)]

        cnot = re.resource_rep(re.ResourceCNOT)
        gate_lst.append(re.GateCount(cnot, n_2))

        return gate_lst

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "num_ctrls": self.num_ctrls,
            "per_eps_error": self.per_eps_error,
        }

    @classmethod
    def resource_rep(cls, num_ctrls, per_eps_error):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "num_ctrls": num_ctrls,
            "per_eps_error": per_eps_error,
        }
        return re.CompressedResourceOp(cls, params)
    

def mottonen_block_encoding_resource(state_vector, error=(1e-3, 0.0), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain Linf-error and resources for MottonenStatePreparation template"""

    prec_error, _ = error
    control_wires = list(range(max_splits))

    num_rotations = max(len(state_vector), 1)
    per_eps_error = prec_error / np.sqrt(num_rotations)

    num_ctrls = num_wires

    res = re.estimate_resources(ResourceMottonenBlockEncoding)(num_ctrls, per_eps_error)

    if verbose:
        print(
            f"Num rotations: {num_rotations} \t| Error/Rotation: {np.round(per_eps_error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.clean_gate_counts
