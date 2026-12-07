"""Cofactor composition with explicit checkpoint and arithmetic workspace."""
from qarton.circuit import Circuit
from .parameters import Parameters
from math import prod
from qarton.circuit import qc_reg_from_bits
from .gates import _mcx
from .ladder import _build_ladder_step, workspace_bits as output_workspace_bits
from .pebbling import cofactor_schedule, inverse_schedule

def workspace_bits(parameters: Parameters) -> int:
    """Checkpoint words, scalar query bit and the actual Luo ladder workspace."""
    if parameters.cofactor_words < 7:
        raise ValueError("Cofactor budget must include A,B,P,Q,X,Z,t")
    return ((parameters.cofactor_words - 7) * parameters.word_bits + 1
            + output_workspace_bits(parameters) + 1)


def _build_cofactor(parameters: Parameters, *, inverse: bool = False) -> Circuit:
    """Ports (A,P,Q,degree,direction,enable,workspace,feedback), unchanged in layout.

    Workspace has workspace_bits(parameters) qubits; feedback has n bits.
    Compute Q=[(p+1)/ell]P into zero, or
    erase that Q when inverse=True. Preserve A,P and controls; clear workspace.
    P is a finite candidate coordinate on A_d=(-1)^direction A.
    Q and internal checkpoints use that same curve; P is never negated.
    Disabled: identity. No acceptance measurements.
    """
    factors = _validate_factor_rows(parameters)
    n, words = parameters.word_bits, parameters.cofactor_words
    steps = cofactor_schedule(factors, parameters.factor_bits, words)
    if inverse:
        steps = inverse_schedule(steps)
    work_bits = workspace_bits(parameters)
    feedback_bits = n
    # Schedule budget includes A,B,P,Q and three fixed arithmetic words X,Z,t.
    # A,P,Q are ports; B is retained by the caller and never borrowed here.
    checkpoint_bits = (words - 7) * n
    ladder_bits = output_workspace_bits(parameters) + 1
    circuit = Circuit()
    A = circuit.add_input_output(n)
    P = circuit.add_input_output(n)
    Q = circuit.add_input_output(n)
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(work_bits)
    feedback = circuit.add_input_output(feedback_bits, classical=True)
    slots = [P, Q, *(workspace[k * n:(k + 1) * n] for k in range(words - 7))]
    scalar = workspace[checkpoint_bits:checkpoint_bits + 1]
    arithmetic = workspace[checkpoint_bits + 1:checkpoint_bits + 1 + ladder_bits]
    # Queries run outside ladder calls, which clear their terminal selection bit.
    borrowed = arithmetic[-1:]

    root = _build_root_pair(parameters)
    queries, ladders = {}, {}
    live = {0, 1} if inverse else {0}
    shared_bits = output_workspace_bits(parameters, shared_inverse=True) - output_workspace_bits(parameters)
    for step in steps:
        base = slots[step.base]
        outputs = qc_reg_from_bits(*(slots[i] for i in step.outputs))
        if step.bit is None:
            # Root placement is its own inverse: write/erase (infinity, base).
            circuit.append(root, base, outputs, enable)
            if step.erase:
                live.difference_update(step.outputs)
            else:
                live.update(step.outputs)
            continue
        key = (step.factor, step.bit)
        if key not in queries:
            queries[key] = _build_factor_bit(parameters, *key)
        terminal = len(step.outputs) == 1
        # Never borrow inputs, outputs, or a retained checkpoint, even on erase.
        free = sorted(set(range(2, len(slots))) - live
                      - {step.base, *step.inputs, *step.outputs})
        shared = not terminal and len(free)*n >= shared_bits
        ladder_key = terminal, step.erase, shared
        if ladder_key not in ladders:
            ladders[ladder_key] = _build_ladder_step(
                parameters, terminal=terminal, inverse=step.erase, shared_inverse=shared)
        bound_work = arithmetic
        if shared:
            extra = qc_reg_from_bits(*(slots[i] for i in free))[:shared_bits]
            bound_work = qc_reg_from_bits(arithmetic[:-1], extra, arithmetic[-1:])
        inputs = qc_reg_from_bits(*(slots[i] for i in step.inputs))
        circuit.append(queries[key], degree, scalar, borrowed)
        circuit.append(ladders[ladder_key],
                       A, base, inputs, outputs, scalar, direction, enable,
                       bound_work, feedback[:n])
        circuit.append(queries[key].inverse(), degree, scalar, borrowed)
        if step.erase:
            live.difference_update(step.outputs)
        else:
            live.update(step.outputs)
    circuit.freeze()
    return circuit



def _validate_factor_rows(parameters: Parameters) -> int:
    """Validate public parameters; return the common factor count, without padding."""
    n, bits = parameters.word_bits, parameters.factor_bits
    rows, degrees = parameters.factor_rows, parameters.degrees
    if n < 1 or not 2 < parameters.p < 1 << n or bits < 1:
        raise ValueError("Cofactor needs positive widths and room for infinity encoding p")
    if not degrees or len(rows) != len(degrees) or not rows[0]:
        raise ValueError("Need one nonempty factor row per degree")
    count = len(rows[0])
    for ell, row in zip(degrees, rows):
        if ell < 3 or ell % 2 == 0 or (parameters.p + 1) % ell:
            raise ValueError("Degrees must be odd divisors >= 3 of p+1")
        if len(row) != count or any(not 1 <= value < 1 << bits for value in row):
            raise ValueError("Factor rows need equal length and positive factors within bit width")
        if prod(row) * ell != parameters.p + 1:
            raise ValueError("Factor row product must equal (p+1)/degree")
    return count



def _build_factor_bit(parameters: Parameters, factor: int, bit: int) -> Circuit:
    """Quantum ports (degree,scalar,borrowed); XOR one public table bit into scalar.

    bit is MSB-first, matching Step.bit. Preserve degree and borrowed; unused
    indices contribute zero. No implicit ancillas or quantum array indexing.
    """
    factors = _validate_factor_rows(parameters)
    if not 0 <= factor < factors or not 0 <= bit < parameters.factor_bits:
        raise ValueError("Factor and bit positions are outside the public table")
    circuit = Circuit()
    degree = circuit.add_input_output(max(1, (len(parameters.degrees) - 1).bit_length()))
    scalar = circuit.add_input_output(1)
    borrowed = circuit.add_input_output(1)
    shift = parameters.factor_bits - 1 - bit
    for i, row in enumerate(parameters.factor_rows):
        if not (row[factor] >> shift) & 1:
            continue
        zeros = [degree[k] for k in range(len(degree)) if not (i >> k) & 1]
        for q in zeros:
            circuit.x(q)
        _mcx(circuit, tuple(degree), scalar[0], borrowed[0])
        for q in reversed(zeros):
            circuit.x(q)
    circuit.freeze()
    return circuit



def _build_root_pair(parameters: Parameters) -> Circuit:
    """Quantum ports (base,pair,enable): enabled XOR of (p,base) into pair.

    p encodes infinity. Used on zero targets for placement and matching targets
    for erasure; preserves base and enable. No workspace or measurements.
    """
    n = parameters.word_bits
    if n < 1 or not 2 < parameters.p < 1 << n:
        raise ValueError("Root pair needs room for infinity encoding p")
    circuit = Circuit()
    base = circuit.add_input_output(n)
    pair = circuit.add_input_output(2 * n)
    enable = circuit.add_input_output(1)
    for k in range(n):
        if (parameters.p >> k) & 1:
            circuit.cx(enable[0], pair[k])
        circuit.ccx(enable[0], base[k], pair[n + k])
    circuit.freeze()
    return circuit
