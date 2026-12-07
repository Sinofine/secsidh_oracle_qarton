"""Top-level action and accepted curve evaluation."""
from qarton.circuit import Circuit
from .parameters import Parameters
from .workspace import _workspace_sizes
from .selection import _build_selection
from .preparation import _build_sample_preparation, workspace_bits as preparation_workspace_bits
from .predicate import _build_good_check, workspace_bits as predicate_workspace_bits
from .image import _build_image, workspace_bits as image_workspace_bits
from .cofactor import _build_cofactor, workspace_bits as cofactor_workspace_bits

def build_action(parameters: Parameters) -> Circuit:
    """Build a Qarton circuit with ports (E, A, work, feedback, checks).

    E: preserved short exponents, with sum(abs(e_i)) <= rounds.
       Each coordinate has rounds.bit_length() magnitude bits, then a sign bit;
       integers are little-endian and zero has sign zero.
    A: input curve, overwritten by the action result.
    work: all auxiliary qubits, initially zero; includes B, P, Q and controls.
          Its size must follow from component allocations and lifetimes.
    feedback: reusable classical arithmetic measurements, initially zero.
    checks: retained classical acceptance records, initially zero;
            2 * rounds * (word_bits + 1) bits. Accept iff all are zero.

    The ideal accepted map preserves E, updates A and clears work. Actual
    rotation error requires separate validation. Babai decoding is not included.
    """
    n, rounds = parameters.word_bits, parameters.rounds
    if n < 1 or rounds < 1 or not parameters.degrees:
        raise ValueError("Positive word size, round count and nonempty degrees required")
    degree_bits = max(1, (len(parameters.degrees) - 1).bit_length())
    scratch_bits, feedback_bits = _workspace_sizes(parameters)

    circuit = Circuit()
    E = circuit.add_input_output(len(parameters.degrees) * (rounds.bit_length() + 1))
    A = circuit.add_input_output(n)
    work = circuit.add_input_output(n + degree_bits + 2 + scratch_bits)
    feedback = circuit.add_input_output(feedback_bits, classical=True)
    checks = circuit.add_input_output(2 * rounds * (n + 1), classical=True)
    B = work[:n]
    degree = work[n:n + degree_bits]
    direction = work[n + degree_bits:n + degree_bits + 1]
    enable = work[n + degree_bits + 1:n + degree_bits + 2]
    scratch = work[n + degree_bits + 2:]
    selection_work = scratch[:rounds.bit_length() + 3]

    evaluate = _build_evaluation(parameters)
    erase = _build_evaluation(parameters, inverse=True)
    for j in range(rounds):
        select = _build_selection(parameters, j)
        circuit.append(select, E, degree, direction, enable, selection_work)

        start = 2 * j * (n + 1)
        circuit.append(evaluate, A, B, scratch, degree, direction, enable,
                       feedback, checks[start:start + n + 1])
        # Swap only enabled branches: (A, F_d(A)) -> (F_d(A), A).
        for a, b in zip(A, B):
            circuit.cx(a, b)
            circuit.ccx(enable[0], b, a)
            circuit.cx(a, b)

        # Erase the old curve in the opposite direction, with fresh checks.
        circuit.x(direction[0])
        circuit.append(erase, A, B, scratch, degree, direction, enable,
                       feedback, checks[start + n + 1:start + 2 * (n + 1)])
        circuit.x(direction[0])
        circuit.append(select.inverse(), E, degree, direction, enable, selection_work)

    circuit.freeze()
    return circuit



def _build_evaluation(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Ports (A, B, scratch, degree, direction, enable, feedback, checks).

    All ports are in-place; only feedback and checks are classical. Preserve A
    and controls, clear scratch. Forward: (A,0) -> (A,F_direction(A)). Inverse:
    (A,F_direction(A)) -> (A,0), for the SAME direction. Disabled: identity on
    quantum data, zero acceptance records. No arbitrary-target XOR contract.

    Both modes prepare fresh samples and run checks forward. Only the image
    operation changes direction; no measured circuit is automatically inverted.
    The promised maps apply to ideal accepted inputs; preparation error and
    acceptance amplitudes still require analysis for the implemented components.
    Reject if any check is nonzero; rejected outputs have no action guarantee.
    """
    n = parameters.word_bits
    scratch_bits, feedback_bits = _workspace_sizes(parameters)
    if scratch_bits < 2 * n + 1:
        raise ValueError("Evaluation needs P, Q, a failure flag and local workspace")
    circuit = Circuit()
    A = circuit.add_input_output(n)
    B = circuit.add_input_output(n)
    scratch = circuit.add_input_output(scratch_bits)
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    feedback = circuit.add_input_output(feedback_bits, classical=True)
    checks = circuit.add_input_output(n + 1, classical=True)
    P, Q = scratch[:n], scratch[n:2 * n]
    failure, local = scratch[2 * n:2 * n + 1], scratch[2 * n + 1:]

    # Preparation can borrow Q as well: no retained cofactor output exists yet.
    circuit.append(_build_sample_preparation(parameters),
                   A, P, degree, direction, enable, scratch[n:n + preparation_workspace_bits(parameters)], feedback[:n])
    circuit.append(_build_cofactor(parameters),
                   A, P, Q, degree, direction, enable, scratch[2 * n:2 * n + cofactor_workspace_bits(parameters)], feedback[:n])
    circuit.append(_build_good_check(parameters),
                   A, P, Q, direction, enable, failure, local[:predicate_workspace_bits(parameters)], feedback[:n])
    circuit.msr(failure[0], checks[0])

    # With the failure flag reset, its slot can again be used by arithmetic.
    circuit.append(_build_image(parameters, inverse=inverse),
                   A, Q, B, degree, direction, enable, scratch[2 * n:2 * n + image_workspace_bits(parameters)], feedback[:n])
    circuit.append(_build_cofactor(parameters, inverse=True),
                   A, P, Q, degree, direction, enable, scratch[2 * n:2 * n + cofactor_workspace_bits(parameters)], feedback[:n])
    circuit.append(_build_sample_preparation(parameters, inverse=True),
                   A, P, degree, direction, enable, scratch[n:n + preparation_workspace_bits(parameters)], feedback[:n])
    # Integer indexing preserves Qarton's classical-bit marker.
    for i, q in enumerate(P):
        circuit.msr(q, checks[i + 1])

    circuit.freeze()
    return circuit
