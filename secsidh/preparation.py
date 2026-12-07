"""Candidate preparation and phase operations using the clean good-point check."""
from qarton.circuit import Circuit
from .parameters import Parameters
from math import acos, atan2, sqrt
from qarton.circuit import ControlledHadamard, ControlledRotationY, qc_reg_from_bits
from .gates import _mcx
from .predicate import _build_good_check, workspace_bits as predicate_workspace_bits
from .cofactor import _build_cofactor, workspace_bits as cofactor_workspace_bits

def workspace_bits(parameters: Parameters) -> int:
    """Temporary Q plus the largest sequential stage; interval needs 2 bits."""
    n = parameters.word_bits
    return max(3, n + max(cofactor_workspace_bits(parameters),
                          1 + max(predicate_workspace_bits(parameters), 2)))


def _build_sample_preparation(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Ports (A,P,degree,direction,enable,workspace,feedback), unchanged in layout.

    Workspace has workspace_bits(parameters) qubits; feedback has n bits.
    It borrows the outer Q and failure slots when appended to evaluation.
    Prepare P from zero, preserving A and controls and clearing workspace.
    Inverse implements the adjoint of the same coherent preparation, using
    explicit reverse arithmetic if feedback is used. Disabled: identity.
    No acceptance measurements here; cofactor and Legendre predicates internal
    to preparation must be uncomputed. Direction includes the curve/twist choice.

    Execution order: V, O, V-adjoint, R0, V. The inverse uses exactly the
    reversed sequence with each operation adjointed, including selected phases.
    """
    n = parameters.word_bits
    work_bits, feedback_bits = workspace_bits(parameters), n
    circuit = Circuit()
    A = circuit.add_input_output(n)
    P = circuit.add_input_output(n)
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(work_bits)
    feedback = circuit.add_input_output(feedback_bits, classical=True)

    V = _build_interval_state(parameters)
    V_inverse = _build_interval_state(parameters, inverse=True)
    O = _build_good_phase(parameters, inverse=inverse)
    R0 = _build_zero_phase(parameters, inverse=inverse)
    if not inverse:
        circuit.append(V, P, enable, workspace[:2])
        circuit.append(O, A, P, degree, direction, enable, workspace, feedback)
        circuit.append(V_inverse, P, enable, workspace[:2])
        circuit.append(R0, P, degree, enable, workspace[:3])
        circuit.append(V, P, enable, workspace[:2])
    else:
        circuit.append(V_inverse, P, enable, workspace[:2])
        circuit.append(R0, P, degree, enable, workspace[:3])
        circuit.append(V, P, enable, workspace[:2])
        circuit.append(O, A, P, degree, direction, enable, workspace, feedback)
        circuit.append(V_inverse, P, enable, workspace[:2])

    circuit.freeze()
    return circuit



def _build_interval_state(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Quantum ports (P,enable,workspace), unchanged in layout.

    Enabled V prepares the uniform state on 1 <= x < p from P=0. Workspace is
    two bits: a zero condition flag and a borrowed bit restored to its input.
    Disabled: identity on all P, with the condition flag initially zero.
    Inverse adjoints the SAME implemented gate sequence on all inputs.
    No measurements or implicit ancillas. Rotation angles use Python floats;
    this is not a high-precision or Clifford+T synthesis implementation.
    """
    n, p = parameters.word_bits, parameters.p
    if n < 1 or not 2 <= p <= 1 << n:
        raise ValueError("Uniform interval requires n >= 1 and 2 <= p <= 2**n")
    circuit = Circuit()
    P = circuit.add_input_output(n)
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(2)
    flag, borrowed = workspace[0], workspace[1]

    def visit(prefix, remaining):
        start, stop = prefix << remaining, (prefix + 1) << remaining
        lo, hi = max(1, start), min(p, stop)
        if lo >= hi or remaining == 0:
            return
        full = lo == start and hi == stop
        controls = (enable[0], *P[remaining:])
        zeros = [P[k] for k in range(remaining, n)
                 if not (prefix >> (k - remaining)) & 1]
        for bit in zeros:
            circuit.x(bit)
        _mcx(circuit, controls, flag, borrowed)
        if full:
            # All suffixes are valid: reuse this condition for their Hadamards.
            for k in range(remaining - 1, -1, -1):
                circuit.append(ControlledHadamard(), qc_reg_from_bits(flag, P[k]))
        else:
            middle = start + (1 << (remaining - 1))
            left = max(0, min(hi, middle) - lo)
            right = hi - lo - left
            if left == 0:
                circuit.cx(flag, P[remaining - 1])
            elif right:
                angle = 2 * atan2(sqrt(right / (hi - lo)), sqrt(left / (hi - lo)))
                circuit.append(ControlledRotationY(angle),
                               qc_reg_from_bits(flag, P[remaining - 1]))
        _mcx(circuit, controls, flag, borrowed)
        for bit in reversed(zeros):
            circuit.x(bit)
        if not full:
            visit(prefix << 1, remaining - 1)
            visit((prefix << 1) | 1, remaining - 1)

    visit(0, n)
    circuit.freeze()
    return circuit.inverse() if inverse else circuit



def _build_good_phase(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Ports (A,P,degree,direction,enable,workspace,feedback), unchanged in layout.

    Apply exp(i*theta) only on enabled good-coordinate branches, preserving
    data and clearing workspace (workspace_bits(parameters) qubits). Compute cofactor and
    goodness, apply phase, then uncompute both; no acceptance measurements.
    For selected ell, g=(p+1)*(ell-1)/(2*ell*(p-1)), theta=acos(1-1/(2*g)).
    Inverse adjoints the same implemented phase; it does not invert the
    goodness condition. Match _build_zero_phase's angle and phase convention.
    """
    n = parameters.word_bits
    work_bits, feedback_bits = workspace_bits(parameters), n
    circuit = Circuit()
    A = circuit.add_input_output(n)
    P = circuit.add_input_output(n)
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(work_bits)
    feedback = circuit.add_input_output(feedback_bits, classical=True)
    Q = workspace[:n]
    flag, local = workspace[n:n + 1], workspace[n + 1:]

    circuit.append(_build_cofactor(parameters),
                   A, P, Q, degree, direction, enable, workspace[n:n + cofactor_workspace_bits(parameters)], feedback[:n])
    check = _build_good_check(parameters)
    circuit.append(check, A, P, Q, direction, enable, flag, local[:predicate_workspace_bits(parameters)], feedback[:n])
    circuit.cx(enable[0], flag[0])  # enabled failure XOR enable = enabled goodness
    circuit.append(_build_selected_phase(parameters, inverse=inverse),
                   degree, flag, local[:2])
    circuit.cx(enable[0], flag[0])
    # The clean predicate XOR is an involution, also on a nonzero flag.
    circuit.append(check, A, P, Q, direction, enable, flag, local[:predicate_workspace_bits(parameters)], feedback[:n])
    circuit.append(_build_cofactor(parameters, inverse=True),
                   A, P, Q, degree, direction, enable, workspace[n:n + cofactor_workspace_bits(parameters)], feedback[:n])
    circuit.freeze()
    return circuit



def _build_selected_phase(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Quantum ports (degree,flag,workspace), unchanged in layout.

    Multiply by exp(i*theta_i) iff degree=i and flag=1. Unused indices are
    identity. Workspace is a zero match bit plus one restored borrowed bit.
    No measurements, implicit ancillas or discarded degree-dependent phases.
    Angles are Python floats, not certified high-precision gate synthesis.
    """
    p = parameters.p
    if p <= 2 or not parameters.degrees:
        raise ValueError("Selected phases require p > 2 and nonempty degrees")
    circuit = Circuit()
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    flag = circuit.add_input_output(1)
    workspace = circuit.add_input_output(2)
    match, borrowed = workspace[0], workspace[1]
    controls = (*degree, flag[0])
    for i, ell in enumerate(parameters.degrees):
        if ell < 3 or ell % 2 == 0 or (p + 1) % ell:
            raise ValueError("Degrees must be odd divisors >= 3 of p+1")
        g = ((p + 1) * (ell - 1)) / (2 * ell * (p - 1))
        if not 0.25 <= g <= 1:
            raise ValueError("Good-coordinate fraction is outside the one-step phase domain")
        angle = acos(1 - 1 / (2 * g))
        zeros = [degree[k] for k in range(len(degree)) if not (i >> k) & 1]
        for bit in zeros:
            circuit.x(bit)
        _mcx(circuit, controls, match, borrowed)
        circuit.phase(angle, match)
        _mcx(circuit, controls, match, borrowed)
        for bit in reversed(zeros):
            circuit.x(bit)
    circuit.freeze()
    return circuit.inverse() if inverse else circuit



def _build_zero_phase(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Quantum ports (P,degree,enable,workspace), unchanged in layout.

    Apply exp(i*theta) only if enable=1 and P is ALL zero, using the selected
    degree's same theta as _build_good_phase. Other branches are unchanged.
    Preserve P and controls. Workspace is three bits: zero-state flag and phase
    match bit initially zero, plus one borrowed bit restored to its input.
    Inverse adjoints the same implemented circuit. No measurements or implicit
    ancillas. Shares _build_selected_phase's floating-point precision limitation.
    """
    n = parameters.word_bits
    if n < 1 or not 2 < parameters.p <= 1 << n:
        raise ValueError("Zero-state phase requires n >= 1 and 2 < p <= 2**n")
    phase = _build_selected_phase(parameters)
    circuit = Circuit()
    P = circuit.add_input_output(n)
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(3)
    zero, borrowed = workspace[0:1], workspace[2]
    controls = (enable[0], *P)
    circuit.x_reg(P)
    _mcx(circuit, controls, zero[0], borrowed)
    circuit.append(phase, degree, zero, workspace[1:3])
    _mcx(circuit, controls, zero[0], borrowed)
    circuit.x_reg(P)
    circuit.freeze()
    return circuit.inverse() if inverse else circuit
