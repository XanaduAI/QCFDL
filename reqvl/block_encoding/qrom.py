import math
import numpy as np
import pennylane.estimator as qre

from pennylane.estimator.resource_operator import (
    CompressedResourceOp,
    GateCount,
    ResourceOperator,
    resource_rep,
)

from state_prep.qrom import ResourceQROM

def qrom_block_encoding_resource(state_vector, error=(1e-3, 0.0), num_wires=None, max_wires=None, max_splits=0, verbose=False):
    """Obtain Linf-error and resources for QROMStatePreparation template"""

    prec_error, _ = error
    control_wires = list(range(max_splits))

    if num_wires is None:
        num_wires = int(np.ceil(np.log2(state_vector.shape[0])))

    num_rotations = np.sqrt(max(len(state_vector), 1))
    num_prec_wires = int(np.log2(np.pi * num_rotations / prec_error))

    wf_creal = np.real_if_close(state_vector, tol=1000)
    gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
    num_work_wires=max(0, max_wires - num_wires - num_prec_wires)

    res = qre.estimate(ResourceQROMBlockEncoding, gate_set=gate_set, tight_wires_budget=False, zeroed_wires=num_work_wires)(
        num_state_qubits=num_wires,         ## @KetpuntoG had to change tight_wires_budget to False because more qubits
        num_precision_wires=num_prec_wires, ## were being requested than provided by `num_work_wires`
        num_work_wires=num_work_wires,
        positive_and_real=np.all(np.isreal(wf_creal)) and np.all(wf_creal >= 0.0)
    )

    if verbose:
        print(
            f"Num rotations: {num_rotations} \t| # Precision wires: {num_prec_wires} \t| \n"
            f"Resources: " + str(res)
        )


    return res.gate_counts


class ResourceQROMBlockEncoding(ResourceOperator):
    r"""Resource class for the QROMStatePreparation template.

    This operation implements the state preparation method described
    in `arXiv:0208112 <https://arxiv.org/abs/quant-ph/0208112>`_.

    Resource Parameters:
        * num_state_qubits (int): number of qubits required to represent the state-vector
        * num_precision_wires (int): number of qubits that specify the precision of the rotation angles
        * num_work_wires (int): additional qubits which optimize the implementation
        * positive_and_real (bool): flag that the coefficients of the statevector are all real and positive.

    Resources:
        The resources for QROMStatePreparation are according to the decomposition as described
        in `arXiv:0208112 <https://arxiv.org/abs/quant-ph/0208112>`_.
    """

    resource_keys = {"num_state_qubits", "num_precision_wires", "positive_and_real", "num_work_wires"}

    def __init__(self, num_state_qubits, num_precision_wires=None, positive_and_real=False, num_work_wires=None, wires=None):
        # Overriding the default init method to allow for CompactState as an input.
        self.num_wires = num_state_qubits
        self.num_work_wires = num_work_wires
        self.num_precision_wires = num_precision_wires
        self.positive_and_real = positive_and_real
        super().__init__(wires=wires)

    @classmethod
    def resource_decomp(
        cls,
        num_state_qubits,
        num_precision_wires,
        positive_and_real,
        num_work_wires,
    ):
        r"""Returns a dictionary representing the resources of the operator. The
        keys are the operators and the associated values are the counts."""
        gate_counts = []
        gate_counts.append(qre.Allocate(num_precision_wires))

        j = num_state_qubits
        num_bitstrings = 2 ** j
        num_bit_flips = max(2 ** (j - 1), 1)

        gate_counts.append(
            GateCount(
                ResourceQROM.resource_rep(
                    num_bitstrings,
                    num_precision_wires,
                    num_bit_flips,
                    select_swap_depth=num_work_wires,  ## @KetpuntoG double check this
                    clean=False,
                )
            )
        )

        gate_counts.append(
            GateCount(
                qre.Adjoint.resource_rep(
                    resource_rep(
                        ResourceQROM,
                        {
                            "num_bitstrings": num_bitstrings,
                            "num_bit_flips": num_bit_flips,
                            "size_bitstring": num_precision_wires,
                            "select_swap_depth": num_work_wires,  ## @KetpuntoG double check this
                            "clean": False,
                        },
                    ),
                )
            )
        )


        t = qre.T.resource_rep()
        h = qre.Hadamard.resource_rep()

        # SemiAdder T-cost estimation.
        # Deduce based in image 1 and non-simetrics cnots: https://arxiv.org/pdf/1709.06648
        # TODO: Update once we have qml.SemiAdder
        gate_counts.append(
            GateCount(
                t,
                (2 * (2 * (num_precision_wires - 1)) + 4 * (2 * num_precision_wires - 1))
            )
        )
        gate_counts.append(GateCount(h, 2))

        if not positive_and_real:
            gate_counts.append(
                GateCount(
                    ResourceQROM.resource_rep(
                        num_bitstrings,
                        num_precision_wires,
                        num_bit_flips,
                        select_swap_depth=num_work_wires,  ## @KetpuntoG double check this
                        clean=False,
                    )
                )
            )

            gate_counts.append(
                GateCount(
                    t,
                    2 * (2 * (num_precision_wires - 1)) + 4 * (2 * num_precision_wires - 1),
                )
            )
            gate_counts.append(GateCount(h, 2))

            gate_counts.append(
                GateCount(
                    qre.Adjoint.resource_rep(
                        resource_rep(
                            ResourceQROM,
                            {
                                "num_bitstrings": num_bitstrings,
                                "num_bit_flips": num_bit_flips,
                                "size_bitstring": num_precision_wires,
                                "select_swap_depth": num_work_wires,  ## @KetpuntoG double check this
                                "clean": False,
                            },
                        ),
                    )
                )
            )

        gate_counts.append(qre.Deallocate(num_precision_wires))
        return gate_counts

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources."""
        return {
            "num_state_qubits": self.num_wires,
            "num_precision_wires": self.num_precision_wires,
            "positive_and_real": self.positive_and_real,
            "num_work_wires": self.num_work_wires,
        }

    @classmethod
    def resource_rep(cls, num_state_qubits, num_precision_wires=None, positive_and_real=False, num_work_wires=None):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "num_state_qubits": num_state_qubits,
            "num_precision_wires": num_precision_wires,
            "positive_and_real": positive_and_real,
            "num_work_wires": num_work_wires,
        }
        return CompressedResourceOp(cls, num_wires=num_state_qubits, params=params)
