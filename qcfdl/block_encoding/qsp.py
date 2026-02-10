### Mottonen Block Encoding

import numpy as np
import scipy as sp

import pennylane as qml
import pennylane.estimator as qre


class ResourceQSPBlockEncoding(qre.ResourceOperator):
    r"""Resource class for the ResourceQSPBlockEncoding template."""

    resource_keys = {"poly_deg", "num_wires"}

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


def qsp_block_encoding_resource(
    state_vector, error=(1e-3, 1e-3), num_wires=None, max_wires=None, num_splits=0, verbose=False
):
    """Obtain Linf-error and resources for QSPBlockEncoding template."""

    _, approx_error = error
    __ = list(range(num_splits))

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    max_poly_deg = 2 ** (num_wires)
    ts_vals = np.sin(2 * np.pi * np.linspace(0, 1, max_poly_deg))

    ix_vals = np.argsort(ts_vals)
    xs_vals, ys_vals = ts_vals[ix_vals], state_vector[ix_vals]
    for poly_deg in np.geomspace(2, max_poly_deg, num_wires).astype(int):
        if poly_deg < 1000: # 2 ** 10 is the maxium we use for the chebyshev fit
            indx = np.linspace(0, len(xs_vals) - 1, min(len(xs_vals), 4 * poly_deg)).astype(int)
            cheb = np.polynomial.Chebyshev.fit(
                xs_vals[indx], ys_vals[indx], deg=poly_deg, domain=[-1, 1]
            )
        else: # Use DCT for larger poly_deg to avoid memory issues with the chebyshev fit
            indx = np.linspace(0, len(xs_vals) - 1, min(2 * poly_deg, len(xs_vals))).astype(int)
            max_points = min(poly_deg, int(2 ** 10))
            xs_vals2 = sp.interpolate.interp1d(
                xs_vals[indx], ys_vals[indx], kind='linear', bounds_error=False, fill_value="extrapolate"
            )(np.cos(np.pi * (np.arange(max_points) + 0.5) / max_points))
            coeffs = sp.fft.dct(xs_vals2, type=2, norm='backward') / max_points
            coeffs[0] /= 2
            cheb = np.polynomial.Chebyshev(coeffs, domain=[-1, 1])

        approx_on_s = cheb(ts_vals)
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
