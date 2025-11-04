import math
import numpy as np
import pennylane as qml
import pennylane.estimator as qre

from pennylane.estimator.resource_operator import (
    CompressedResourceOp,
    GateCount,
    ResourceOperator,
    resource_rep,
)

from qcfdl.wf_utils import eval_approx_vec


def qrom_prep_resource(
    state_vector, error=(1e-3, 0.0), num_wires=None, max_wires=None, num_splits=0, verbose=False
):
    """Obtain L2-error and resources for QROMStatePreparation template"""

    prec_error, _ = error
    split_dims = np.linspace(0, len(state_vector), 2**num_splits + 1).astype(int)

    resource_counts = []
    for split in range(len(split_dims) - 1):

        split_state_vector = state_vector[split_dims[split] : split_dims[split + 1]]

        if num_wires is None:
            num_wires = int(np.ceil(np.log2(len(split_state_vector))))

        num_rotations = len(split_state_vector) - 1
        num_prec_wires = int(np.log2(np.pi * np.sqrt(num_rotations) / prec_error))

        wf_creal = np.real_if_close(split_state_vector, tol=1000)
        gate_set = {"Hadamard", "S", "T", "CNOT", "GlobalPhase"}
        num_work_wires = max(0, max_wires - num_wires - num_prec_wires - num_splits)

        qrom_state_prep = ResourceQROMStatePreparation(
            num_state_qubits=num_wires,
            num_precision_wires=num_prec_wires,
            num_work_wires=num_work_wires,
            positive_and_real=np.all(np.isreal(wf_creal)) and np.all(wf_creal >= 0.0),
        )

        if num_splits == 0:
            res = qre.estimate(
                qrom_state_prep,
                gate_set=gate_set,
                tight_wires_budget=False,
                zeroed_wires=num_work_wires,
            )
        else:
            res = qre.estimate(
                qre.Controlled(
                    qrom_state_prep,
                    num_ctrl_wires=num_splits,
                    num_zero_ctrl=bin(split)[2:].zfill(num_splits).count("0"),
                ),
                gate_set=gate_set,
                tight_wires_budget=False,
                zeroed_wires=num_work_wires,
            )

        resource_counts.append(res.gate_counts)

        if verbose:
            print(
                f"Num `rotations`: {num_rotations} \t| # Precision wires: {num_prec_wires} \t| \n"
                f"Resources: " + str(res)
            )

    return resource_counts[0] if len(resource_counts) == 1 else resource_counts


class ResourceQROMStatePreparation(ResourceOperator):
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

    resource_keys = {
        "num_state_qubits",
        "num_work_wires",
        "num_precision_wires",
        "positive_and_real",
    }

    def __init__(
        self,
        num_state_qubits,
        num_precision_wires=None,
        positive_and_real=False,
        num_work_wires=None,
        wires=None,
    ):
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

        for j in range(1, num_state_qubits):
            num_bitstrings = 2**j
            num_bit_flips = max(2 ** (j - 1), 1)

            gate_counts.append(
                GateCount(
                    ResourceQROM.resource_rep(
                        num_bitstrings,
                        num_precision_wires,
                        num_bit_flips,
                        select_swap_depth=num_work_wires // num_precision_wires + 1,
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
                                "select_swap_depth": num_work_wires // num_precision_wires + 1,
                                "clean": False,
                            },
                        ),
                    )
                )
            )

        t = qre.T.resource_rep()
        h = qre.Hadamard.resource_rep()

        # SemiAdder T-cost estimation. Deduce based in image 1 and non-simetrics cnots: https://arxiv.org/pdf/1709.06648
        # TODO: Update once we have qml.SemiAdder
        gate_counts.append(
            GateCount(
                t,
                (2 * (2 * (num_precision_wires - 1)) + 4 * (2 * num_precision_wires - 1))
                * num_state_qubits,
            )
        )
        gate_counts.append(GateCount(h, 2 * num_state_qubits))

        if not positive_and_real:
            gate_counts.append(
                GateCount(
                    ResourceQROM.resource_rep(
                        2**num_state_qubits,
                        num_precision_wires,
                        2 ** (num_state_qubits - 1),
                        select_swap_depth=num_work_wires // num_precision_wires + 1,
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
            gate_counts.append(GateCount(h, 2 * num_state_qubits))

            gate_counts.append(
                GateCount(
                    qre.Adjoint.resource_rep(
                        resource_rep(
                            ResourceQROM,
                            {
                                "num_bitstrings": num_bitstrings,
                                "num_bit_flips": num_bit_flips,
                                "size_bitstring": num_precision_wires,
                                "select_swap_depth": num_work_wires // num_precision_wires + 1,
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
    def resource_rep(
        cls,
        num_state_qubits,
        num_precision_wires=None,
        positive_and_real=False,
        num_work_wires=None,
    ):
        r"""Returns a compressed representation needed to compute a resource estimation."""
        params = {
            "num_state_qubits": num_state_qubits,
            "num_precision_wires": num_precision_wires,
            "positive_and_real": positive_and_real,
            "num_work_wires": num_work_wires,
        }
        return CompressedResourceOp(cls, num_wires=num_state_qubits, params=params)


class ResourceQROM(ResourceOperator):
    """Resource class for the QROM template.

    Args:
        num_bitstrings (int): the number of bitstrings that are to be encoded
        size_bitstring (int): the length of each bitstring
        num_bit_flips (int, optional): The total number of :math:`1`'s in the dataset. Defaults to
            :code:`(num_bitstrings * size_bitstring) // 2`, which is half the dataset.
        clean (bool, optional): Determine if allocated qubits should be reset after the computation
            (at the cost of higher gate counts). Defaults to :code`True`.
        select_swap_depth (Union[int, None], optional): A natural number that determines if data
            will be loaded in parallel by adding more rows following Figure 1.C of `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_.
            Defaults to :code:`None`, which internally determines the optimal depth.
        wires (Sequence[int], optional): the wires the operation acts on

    Resources:
        The resources for QROM are taken from the following two papers:
        `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_ (Figure 1.C) for
        :code:`clean = False` and `Berry et al. (2019) <https://arxiv.org/pdf/1902.02134>`_
        (Figure 4) for :code:`clean = True`.

    .. seealso:: :class:`~.QROM`

    **Example**

    The resources for this operation are computed using:

    >>> qrom = plre.ResourceQROM(
    ...     num_bitstrings=10,
    ...     size_bitstring=4,
    ... )
    >>> print(plre.estimate_resources(qrom))
    --- Resources: ---
    Total qubits: 11
    Total gates : 178.0
    Qubit breakdown:
     clean qubits: 3, dirty qubits: 0, algorithmic qubits: 8
    Gate breakdown:
     {'Hadamard': 56, 'X': 34, 'CNOT': 72.0, 'Toffoli': 16}

    """

    resource_keys = {
        "num_bitstrings",
        "size_bitstring",
        "num_bit_flips",
        "select_swap_depth",
        "clean",
    }

    @staticmethod
    def _t_optimized_select_swap_width(num_bitstrings, size_bitstring, max_wires=None):
        opt_width_continuous = math.sqrt((2 / 3) * (num_bitstrings / size_bitstring))
        w1 = 2 ** math.floor(math.log2(opt_width_continuous))
        w2 = 2 ** math.ceil(math.log2(opt_width_continuous))

        # The continuous solution could be non-physical
        w1, w2 = max(1, w1), max(1, w2)
        if max_wires is not None:
            w1, w2 = min(w1, max_wires), min(w2, max_wires)

        def t_cost_func(w):
            return 4 * (math.ceil(num_bitstrings / w) - 2) + 6 * (w - 1) * size_bitstring

        if t_cost_func(w2) < t_cost_func(w1):
            return w2
        return w1

    def __init__(
        self,
        num_bitstrings,
        size_bitstring,
        num_bit_flips=None,
        clean=True,
        select_swap_depth=None,
        wires=None,
    ) -> None:
        self.clean = clean
        self.num_bitstrings = num_bitstrings
        self.size_bitstring = size_bitstring
        self.num_bit_flips = num_bit_flips or (num_bitstrings * size_bitstring / 2)

        if wires is not None:
            self.num_wires = len(wires)
            assert self.num_wires > size_bitstring
            self.num_control_wires = self.num_wires - size_bitstring
            assert self.num_control_wires >= math.ceil(math.log2(num_bitstrings))

        else:
            self.num_control_wires = math.ceil(math.log2(num_bitstrings))
            self.num_wires = size_bitstring + self.num_control_wires

        self.select_swap_depth = select_swap_depth
        super().__init__(wires=wires)

    @classmethod
    def resource_decomp(
        cls,
        num_bitstrings,
        size_bitstring,
        num_bit_flips,
        select_swap_depth=None,
        clean=True,
        **kwargs,
    ) -> list[GateCount]:
        r"""Returns a list of GateCount objects representing the operator's resources.

        Args:
            num_bitstrings (int): the number of bitstrings that are to be encoded
            size_bitstring (int): the length of each bitstring
            num_bit_flips (int, optional): The total number of :math:`1`'s in the dataset. Defaults to
                :code:`(num_bitstrings * size_bitstring) // 2`, which is half the dataset.
            clean (bool, optional): Determine if allocated qubits should be reset after the computation
                (at the cost of higher gate counts). Defaults to :code`True`.
            select_swap_depth (Union[int, None], optional): A natural number that determines if data
                will be loaded in parallel by adding more rows following Figure 1.C of `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_.
                Defaults to :code:`None`, which internally determines the optimal depth.
            wires (Sequence[int], optional): the wires the operation acts on

        Resources:
            The resources for QROM are taken from the following two papers:
            `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_ (Figure 1.C) for
            :code:`clean = False` and `Berry et al. (2019) <https://arxiv.org/pdf/1902.02134>`_
            (Figure 4) for :code:`clean = True`.

            Note: we use the unary iterator trick to implement the Select. This
            implementation assumes we have access to :math:`n - 1` additional
            work qubits, where :math:`n = \left\lceil log_{2}(N) \right\rceil` and :math:`N` is
            the number of batches of unitaries to select.
        """

        if select_swap_depth:
            select_swap_depth = 2 ** math.floor(math.log2(select_swap_depth))
        W_opt = select_swap_depth or ResourceQROM._t_optimized_select_swap_width(
            num_bitstrings, size_bitstring, max(select_swap_depth, 1)
        )
        L_opt = math.ceil(num_bitstrings / W_opt)
        l = math.ceil(math.log2(L_opt))

        gate_cost = []
        gate_cost.append(
            qre.Allocate((W_opt - 1) * size_bitstring + (l - 1))
        )  # Swap registers + work_wires for UI trick

        x = resource_rep(qre.X)
        cnot = resource_rep(qre.CNOT)
        l_elbow = resource_rep(qre.TemporaryAND)
        r_elbow = resource_rep(qre.Adjoint, {"base_cmpr_op": l_elbow})
        hadamard = resource_rep(qre.Hadamard)

        swap_clean_prefactor = 1
        select_clean_prefactor = 1

        if clean:
            gate_cost.append(GateCount(hadamard, 2 * size_bitstring))
            swap_clean_prefactor = 4
            select_clean_prefactor = 2

        # SELECT cost:
        gate_cost.append(
            GateCount(x, select_clean_prefactor * (2 * (L_opt - 2) + 1))
        )  # conjugate 0 controlled toffolis + 1 extra X gate from un-controlled unary iterator decomp
        gate_cost.append(
            GateCount(
                cnot, select_clean_prefactor * (L_opt - 2) + select_clean_prefactor * num_bit_flips
            )  # num CNOTs in unary iterator trick   +   each unitary in the select is just a CNOT
        )
        gate_cost.append(GateCount(l_elbow, select_clean_prefactor * (L_opt - 2)))
        gate_cost.append(GateCount(r_elbow, select_clean_prefactor * (L_opt - 2)))

        gate_cost.append(qre.Deallocate(l - 1))  # release UI trick work wires

        # # SWAP cost:
        ctrl_swap = resource_rep(qre.CSWAP)
        gate_cost.append(GateCount(ctrl_swap, swap_clean_prefactor * (W_opt - 1) * size_bitstring))

        if clean:
            gate_cost.append(qre.Deallocate((W_opt - 1) * size_bitstring))  # release Swap registers

        return gate_cost

    @classmethod
    def single_controlled_res_decomp(
        cls,
        num_bitstrings,
        size_bitstring,
        num_bit_flips,
        select_swap_depth,
        clean,
    ):
        r"""The resource decomposition for QROM controlled on a single wire."""
        W_opt = select_swap_depth or ResourceQROM._t_optimized_select_swap_width(
            num_bitstrings,
            size_bitstring,
        )
        L_opt = math.ceil(num_bitstrings / W_opt)
        l = math.ceil(math.log2(L_opt))

        gate_cost = []
        gate_cost.append(
            qre.Allocate((W_opt - 1) * size_bitstring + l)
        )  # Swap registers + work_wires for UI trick

        x = resource_rep(qre.X)
        cnot = resource_rep(qre.CNOT)
        l_elbow = resource_rep(qre.TemporaryAND)
        r_elbow = resource_rep(qre.Adjoint, {"base_cmpr_op": l_elbow})
        hadamard = resource_rep(qre.Hadamard)

        swap_clean_prefactor = 1
        select_clean_prefactor = 1

        if clean:
            gate_cost.append(GateCount(hadamard, 2 * size_bitstring))
            swap_clean_prefactor = 4
            select_clean_prefactor = 2

        # SELECT cost:
        gate_cost.append(
            GateCount(x, select_clean_prefactor * (2 * (L_opt - 1)))
        )  # conjugate 0 controlled toffolis
        gate_cost.append(
            GateCount(
                cnot, select_clean_prefactor * (L_opt - 1) + select_clean_prefactor * num_bit_flips
            )  # num CNOTs in unary iterator trick   +   each unitary in the select is just a CNOT
        )
        gate_cost.append(GateCount(l_elbow, select_clean_prefactor * (L_opt - 1)))
        gate_cost.append(GateCount(r_elbow, select_clean_prefactor * (L_opt - 1)))

        gate_cost.append(qre.Deallocate(l))  # release UI trick work wires

        # SWAP cost:
        w = math.ceil(math.log2(W_opt))
        ctrl_swap = qre.CSWAP.resource_rep()
        gate_cost.append(qre.Allocate(1))  # need one temporary qubit for l/r-elbow to control SWAP

        gate_cost.append(GateCount(l_elbow, w))
        gate_cost.append(GateCount(ctrl_swap, swap_clean_prefactor * (W_opt - 1) * size_bitstring))
        gate_cost.append(GateCount(r_elbow, w))

        gate_cost.append(qre.Deallocate(1))  # temp wires
        if clean:
            gate_cost.append(
                qre.Deallocate((W_opt - 1) * size_bitstring)
            )  # release Swap registers + temp wires
        return gate_cost

    @classmethod
    def controlled_resource_decomp(
        cls,
        num_ctrl_wires: int,
        num_zero_ctrl: int,
        target_resource_params: dict | None = None,
    ):
        r"""Returns a list representing the resources for a controlled version of the operator.

        Args:
            ctrl_num_ctrl_wires (int): the number of qubits the operation is controlled on
            ctrl_num_ctrl_values (int): the number of control qubits, that are controlled when in the :math:`|0\rangle` state
            num_bitstrings (int): the number of bitstrings that are to be encoded
            size_bitstring (int): the length of each bitstring
            num_bit_flips (int, optional): The total number of :math:`1`'s in the dataset. Defaults to
                :code:`(num_bitstrings * size_bitstring) // 2`, which is half the dataset.
            clean (bool, optional): Determine if allocated qubits should be reset after the computation
                (at the cost of higher gate counts). Defaults to :code`True`.
            select_swap_depth (Union[int, None], optional): A natural number that determines if data
                will be loaded in parallel by adding more rows following Figure 1.C of `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_.
                Defaults to :code:`None`, which internally determines the optimal depth.

        Resources:
            The resources for QROM are taken from the following two papers:
            `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_ (Figure 1.C) for
            :code:`clean = False` and `Berry et al. (2019) <https://arxiv.org/pdf/1902.02134>`_
            (Figure 4) for :code:`clean = True`.

            Note: we use the single-controlled unary iterator trick to implement the Select. This
            implementation assumes we have access to :math:`n - 1` additional work qubits,
            where :math:`n = \ceil{log_{2}(N)}` and :math:`N` is the number of batches of
            unitaries to select.

        Returns:
            list[GateCount]: A list of GateCount objects, where each object
            represents a specific quantum gate and the number of times it appears
            in the decomposition.
        """
        gate_cost = []
        num_bitstrings = target_resource_params["num_bitstrings"]
        size_bitstring = target_resource_params["size_bitstring"]
        num_bit_flips = target_resource_params.get("num_bit_flips", None)
        select_swap_depth = target_resource_params.get("select_swap_depth", None)
        clean = target_resource_params.get("clean", True)

        if num_zero_ctrl:
            x = qre.X.resource_rep()
            gate_cost.append(GateCount(x, 2 * num_zero_ctrl))

        if num_bit_flips is None:
            num_bit_flips = (num_bitstrings * size_bitstring) // 2

        single_ctrl_cost = cls.single_controlled_res_decomp(
            num_bitstrings=num_bitstrings,
            size_bitstring=size_bitstring,
            num_bit_flips=num_bit_flips,
            select_swap_depth=select_swap_depth,
            clean=clean,
        )

        if num_ctrl_wires == 1:
            gate_cost.extend(single_ctrl_cost)
            return gate_cost

        gate_cost.append(qre.Allocate(1))
        gate_cost.append(GateCount(qre.MultiControlledX.resource_rep(num_ctrl_wires, 0)))
        gate_cost.extend(single_ctrl_cost)
        gate_cost.append(GateCount(qre.MultiControlledX.resource_rep(num_ctrl_wires, 0)))
        gate_cost.append(qre.Deallocate(1))
        return gate_cost

    @property
    def resource_params(self) -> dict:
        r"""Returns a dictionary containing the minimal information needed to compute the resources.

        Returns:
            dict: A dictionary containing the resource parameters:
                * num_bitstrings (int): the number of bitstrings that are to be encoded
                * size_bitstring (int): the length of each bitstring
                * num_bit_flips (int, optional): The total number of :math:`1`'s in the dataset. Defaults to :code:`(num_bitstrings * size_bitstring) // 2`, which is half the dataset.
                * clean (bool, optional): Determine if allocated qubits should be reset after the computation (at the cost of higher gate counts). Defaults to :code`True`.
                * select_swap_depth (Union[int, None], optional): A natural number that determines if data will be loaded in parallel by adding more rows following Figure 1.C of `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_. Defaults to :code:`None`, which internally determines the optimal depth.

        """

        return {
            "num_bitstrings": self.num_bitstrings,
            "size_bitstring": self.size_bitstring,
            "num_bit_flips": self.num_bit_flips,
            "select_swap_depth": self.select_swap_depth,
            "clean": self.clean,
        }

    @classmethod
    def resource_rep(
        cls,
        num_bitstrings,
        size_bitstring,
        num_bit_flips=None,
        clean=True,
        select_swap_depth=None,
    ) -> CompressedResourceOp:  # pylint: disable=too-many-arguments
        r"""Returns a compressed representation containing only the parameters of
        the Operator that are needed to compute a resource estimation.

        Args:
            num_bitstrings (int): the number of bitstrings that are to be encoded
            size_bitstring (int): the length of each bitstring
            num_bit_flips (int, optional): The total number of :math:`1`'s in the dataset. Defaults to
                :code:`(num_bitstrings * size_bitstring) // 2`, which is half the dataset.
            clean (bool, optional): Determine if allocated qubits should be reset after the computation
                (at the cost of higher gate counts). Defaults to :code`True`.
            select_swap_depth (Union[int, None], optional): A natural number that determines if data
                will be loaded in parallel by adding more rows following Figure 1.C of `Low et al. (2024) <https://arxiv.org/pdf/1812.00954>`_.
                Defaults to :code:`None`, which internally determines the optimal depth.

        Returns:
            CompressedResourceOp: the operator in a compressed representation
        """
        if num_bit_flips is None:
            num_bit_flips = num_bitstrings * size_bitstring // 2

        num_wires = size_bitstring + math.ceil(math.log2(num_bitstrings))
        params = {
            "num_bitstrings": num_bitstrings,
            "num_bit_flips": num_bit_flips,
            "size_bitstring": size_bitstring,
            "select_swap_depth": select_swap_depth,
            "clean": clean,
        }
        return CompressedResourceOp(cls, num_wires, params)
