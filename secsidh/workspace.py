"""Shared workspace peak from the live registers at each action stage."""
from .parameters import Parameters
from .preparation import workspace_bits as preparation_workspace_bits
from .cofactor import workspace_bits as cofactor_workspace_bits
from .predicate import workspace_bits as predicate_workspace_bits
from .image import workspace_bits as image_workspace_bits


def _workspace_sizes(parameters: Parameters) -> tuple[int, int]:
    """Return (shared scratch qubits, reusable classical feedback bits).

    Excludes B, degree, direction, enable and retained acceptance checks.
    Offsets match evaluation's P, Q and failure slots. Preparation borrows
    the future Q slot; image borrows the measured-and-reset failure slot.
    All arithmetic components expose n reusable classical feedback bits.
    """
    n = parameters.word_bits
    scratch = max(
        parameters.rounds.bit_length() + 3,              # Selection alone.
        n + preparation_workspace_bits(parameters),    # Keep P.
        2*n + cofactor_workspace_bits(parameters),      # Keep P, Q.
        2*n + 1 + predicate_workspace_bits(parameters), # Keep P, Q, failure.
        2*n + image_workspace_bits(parameters),         # Keep P, Q.
    )
    return scratch, n
