### Mottonen Block Encoding

import numpy as np
import pennylane as qml
import pennylane.estimator as qre


class ResourceQSPBlockEncoding(qre.ResourceOperator):
    r"""Resource class for the ResourceQSPBlockEncoding template."""

    resource_keys = {"poly_deg", "num_wires"} ###

    def __init__(self, poly_deg, num_wires, wires=None):
        self.num_wires = num_wires
        self.poly_deg = poly_deg
        super().__init__(wires=wires)

    @classmethod
    def resource_decomp(cls, poly_deg, num_wires):
        r"""Returns a dictionary representing the resources of the operator.
        The keys are the operators and the associated values are the counts."""

        gate_lst = []

        cry = qre.resource_rep(qre.CRY)
        gate_lst.append(qre.GateCount(cry, num_wires * poly_deg))

        return gate_lst

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "poly_deg": self.poly_deg,
            "num_wires": self.num_wires,
        }

    @classmethod
    def resource_rep(cls, poly_deg, num_wires):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "poly_deg": poly_deg,
            "num_wires": num_wires,
        }
        return qre.CompressedResourceOp(cls, num_wires, params)


def qsp_block_encoding_resource(state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain Linf-error and resources for QSPBlockEncoding template."""

    prec_error, approx_error = error
    control_wires = list(range(max_splits))

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    max_poly_deg = 2 ** (num_wires)
    poly_degs = np.geomspace(2, num_wires, max_poly_deg)

    xs = np.sin(np.arange(max_poly_deg))
    for poly_deg in np.round(poly_degs).astype(int):
        cheb = np.polynomial.Chebyshev.fit(xs, state_vector, poly_deg, domain=[-1,1])
        approx_on_s = cheb(xs)
        error = np.max(np.abs(approx_on_s - state_vector))
        if error <= approx_error:
            break

    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}


    res = qre.estimate(ResourceQSPBlockEncoding, gate_set=gate_set)(
        poly_deg=int(poly_deg), num_wires=num_wires
    )

    if verbose:
        print(
            f"Poly deg: {poly_deg} \t| Linf Error: {np.round(error, 6)} \t| \n"
            f"Resources: " + str(res)
        )

    return res.gate_counts
