"""Three-field-word ladder arithmetic using Luo's retained EEA boundary."""
from qarton.circuit import Circuit, qc_reg_from_bits
from .luo import primitive, history_bits
from .gates import _mcx
from .parameters import Parameters


def workspace_bits(parameters, *, shared_inverse=False):
    n, p = parameters.word_bits, parameters.p
    if n < 5 or p < 3 or p % 2 == 0 or p >= 1 << n:
        raise ValueError('Luo ladder needs an odd modulus, infinity encoding and n >= 5')
    return (3*n + history_bits(p) + (2 if n > max(p.bit_length(), 5) else 3)
            + (2*n + 10 if shared_inverse else 0))


def build_output(parameters, *, addition, inverse=False):
    """Pair/base use coordinates on A_d=(-1)^direction A; inputs preserved."""
    return _build_coordinates(parameters, addition=addition, inverse=inverse)


def _build_coordinates(parameters, *, addition=None, inverse=False):
    """addition=None writes both coordinates using one shared inversion."""
    shared = addition is None
    n, p = parameters.word_bits, parameters.p
    circuit = Circuit()
    A = circuit.add_input_output(n)
    base = circuit.add_input_output(n)
    pair = circuit.add_input_output(2*n)
    target = circuit.add_input_output(2*n if shared else n)
    scalar = circuit.add_input_output(1)
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(workspace_bits(parameters, shared_inverse=shared))
    feedback = circuit.add_input_output(n, classical=True)
    X, Z, t = workspace[:n], workspace[n:2*n], workspace[2*n:3*n]
    history = workspace[3*n:3*n + history_bits(p)]
    fixed = workspace[:workspace_bits(parameters)]
    special, merge = fixed[-2:]
    # During separate normalization, EEA uses only t[:p.bit_length()]
    # and output multiplication uses t[:5]. Clear zero before reusing all of t.
    zero = t[-1] if n > max(p.bit_length(), 5) else fixed[-3]
    z0, z1 = history[:2]
    helpers = history[2:8]
    if shared:
        extra = workspace[len(fixed):]
        denominators = (extra[:n], extra[n:2*n])
        zeros = extra[2*n:2*n+2]
        z0, z1 = extra[2*n+2:2*n+4]
        helpers = extra[2*n+4:]  # Numerators run while EEA history is live.
    U, V = pair[:n], pair[n:]

    def toggle(controls, out):
        _mcx(circuit, tuple(controls), out, scalar[0])

    def equal(word, value, out):
        zeros = [bit for i, bit in enumerate(word) if not (value >> i) & 1]
        for bit in zeros:
            circuit.x(bit)
        toggle(word, out)
        for bit in reversed(zeros):
            circuit.x(bit)

    def xor_const(word, value, control):
        for i, bit in enumerate(word):
            if (value >> i) & 1:
                circuit.cx(control, bit)

    def swap(left, right, control):
        for a, b in zip(left, right):
            circuit.cx(a, b)
            circuit.ccx(control, b, a)
            circuit.cx(a, b)

    def call(kind, operands, reverse=False, value=0, control=None, aux=None):
        aux = helpers if aux is None else aux
        if kind in ('mul', 'square'):
            wires = (*operands, aux[:5 if kind == 'mul' else 6])
            external = control is not None
        elif kind == 'eea':
            core = p.bit_length()
            wires = (Z[:core], t[:core], history)
            external = False
        elif kind == 'double':
            wires = (*operands, A, aux[:4])
            external = False
        else:
            external = False
            # Native add/const/neg have their own quantum control.
            if control is None:
                circuit.x(merge)
                control = merge
                unconditional = True
            else:
                unconditional = False
            wires = ((control,), *operands,
                     *((A,) if kind == 'const' else ()),
                     aux[:5 if kind == 'add' else 4])
        child = primitive(kind, n, p, reverse, value, external)
        binding = qc_reg_from_bits(*wires, *((control,) if external else ()), scalar)
        circuit.append(child, binding, feedback[:child.nbr_cbits()])
        if kind not in ('mul', 'square', 'eea', 'double') and unconditional:
            circuit.x(merge)

    def lift(addition, reverse=False):
        if reverse and not addition:
            swap(U, V, scalar[0])
            swap((z0,), (z1,), scalar[0])
        for word, flag in (((V, z1), (U, z0)) if reverse else ((U, z0), (V, z1))):
            if not reverse:
                equal(word, p, flag)
                circuit.x(flag)
            circuit.x(flag)
            xor_const(word, p ^ 1, flag)
            circuit.x(flag)
            if reverse:
                circuit.x(flag)
                equal(word, p, flag)
        if not reverse and not addition:
            swap(U, V, scalar[0])
            swap((z0,), (z1,), scalar[0])

    def formulas(addition):
        denominator, numerator = [], []
        ops = denominator
        def op(kind, *regs, reverse=False, value=0, control=None):
            ops.append((kind, regs, reverse, value, control))
        if addition:
            op('add', V, t, control=z0)
            op('add', U, t, reverse=True, control=z1)
            op('square', t, X)
            op('mul', base, X, Z)
            op('square', t, X, reverse=True)
            op('add', U, t, control=z1)
            op('add', V, t, reverse=True, control=z0)
            ops = numerator
            op('mul', U, V, t)
            # z0*z1 is held in merge only for the constant adjustment.
            op('both', t, reverse=True)
            op('square', t, X)
            op('both', t)
            op('mul', U, V, t, reverse=True)
        else:
            op('square', U, t)
            for operand in (A, U):
                op('mul', operand, t, X)
                op('add', X, Z, control=z0)
                op('mul', operand, t, X, reverse=True)
            op('add', U, Z, control=z0)
            op('square', U, t, reverse=True)
            op('double', Z)
            op('double', Z)
            ops = numerator
            op('square', U, t)
            op('const', t, value=1, reverse=True, control=z0)
            op('square', t, X)
            op('const', t, value=1, control=z0)
            op('square', U, t, reverse=True)
        return denominator, numerator

    def formula(addition, part=None, reverse=False):
        denominator, numerator = formulas(addition)
        if part == "denominator":
            ops = denominator
        elif part == "numerator":
            ops = numerator
        else:
            ops = denominator + numerator
        lift(addition)
        for kind, operands, undo, value, control in (reversed(ops) if reverse else ops):
            if kind == 'both':
                circuit.ccx(z0, z1, merge)
                call('const', operands, undo ^ reverse, 1, merge)
                circuit.ccx(z0, z1, merge)
            else:
                safe_base = kind == 'mul' and operands[0] is base
                if safe_base:
                    equal(base, p, merge)
                    xor_const(base, p, merge)
                call(kind, operands, undo ^ reverse, value, control)
                if safe_base:
                    xor_const(base, p, merge)
                    equal(base, p, merge)
        lift(addition, True)

    def write_finite(out, reciprocal, zero):
        circuit.x(special)
        circuit.x(zero)
        toggle((enable[0], special, zero), merge)
        circuit.x(zero)
        circuit.x(special)
        call('mul', (X, reciprocal, out), inverse, control=merge,
             aux=helpers if shared else t[:5])
        circuit.x(special)
        circuit.x(zero)
        toggle((enable[0], special, zero), merge)
        circuit.x(zero)
        circuit.x(special)

    def write_infinity(out, zero, addition):
        circuit.x(special)
        toggle((enable[0], special, zero), merge)
        xor_const(out, p, merge)
        toggle((enable[0], special, zero), merge)
        circuit.x(special)
        controls = (enable[0], special, base[0]) if addition else (enable[0], special)
        toggle(controls, merge)
        xor_const(out, p, merge)
        toggle(controls, merge)

    call('neg', (A, base), control=direction[0])
    equal(base, 0, special)
    equal(base, p, special)
    if shared:
        swap(target[:n], target[n:], scalar[0])
        for i, denominator in enumerate(denominators):
            formula(bool(i), "denominator")
            circuit.swap_reg(Z, denominator)
            equal(denominator, 0, zeros[i])
            call('const', (denominator,), value=1, control=zeros[i])
        call('mul', (*denominators, Z))
        call('eea', ())
        for i in ((1, 0) if inverse else (0, 1)):
            out = target[i*n:(i+1)*n]
            formula(bool(i), "numerator")
            call('mul', (denominators[1-i], Z, t))
            write_finite(out, t, zeros[i])
            call('mul', (denominators[1-i], Z, t), True)
            formula(bool(i), "numerator", True)
            write_infinity(out, zeros[i], bool(i))
        call('eea', (), True)
        call('mul', (*denominators, Z), True)
        for i in (1, 0):
            denominator = denominators[i]
            call('const', (denominator,), True, 1, zeros[i])
            equal(denominator, 0, zeros[i])
            circuit.swap_reg(Z, denominator)
            formula(bool(i), "denominator", True)
        swap(target[:n], target[n:], scalar[0])
    else:
        formula(addition)
        equal(Z, 0, zero)
        call('const', (Z,), value=1, control=zero)
        call('eea', ())
        write_finite(target, Z, zero)
        call('eea', (), True)
        call('const', (Z,), True, 1, zero)
        write_infinity(target, zero, addition)
        equal(Z, 0, zero)
        formula(addition, reverse=True)
    equal(base, p, special)
    equal(base, 0, special)
    call('neg', (A, base), control=direction[0])
    circuit.freeze()
    return circuit


def _build_ladder_step(parameters: Parameters, *, terminal: bool, inverse: bool = False,
                       shared_inverse: bool = False) -> Circuit:
    """Ports (A,base,pair,target,scalar,direction,enable,workspace,feedback).

    Preserve inputs/controls. From adjacent multiples (U,V) of base, scalar=0
    yields (2U,U+V), scalar=1 yields (U+V,2V). Terminal writes only the FIRST
    coordinate to an n-bit target; ordinary steps write a 2*n-bit pair.
    Forward requires zero target; inverse erases the corresponding target.
    Infinity uses p. Disabled: identity. All ports keep their layout.

    Base and pair are on A_d=(-1)^direction A. Workspace is the coordinate
    workspace plus one terminal selection bit: three field words, the actual
    Luo EEA history and three or four control bits. Feedback has word_bits bits.
    shared_inverse additionally borrows two field words and ten helper/flag bits;
    these must start zero and are cleared on return.
    """
    n = parameters.word_bits
    if shared_inverse and terminal:
        raise ValueError("Shared inversion requires two outputs")
    work_bits = workspace_bits(parameters, shared_inverse=shared_inverse) + 1
    feedback_bits = n
    circuit = Circuit()
    A = circuit.add_input_output(n)
    base = circuit.add_input_output(n)
    pair = circuit.add_input_output(2 * n)
    target = circuit.add_input_output(n if terminal else 2 * n)
    scalar = circuit.add_input_output(1)
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    workspace = circuit.add_input_output(work_bits)
    feedback = circuit.add_input_output(feedback_bits, classical=True)
    # Keep X,Z,t at the start of arithmetic workspace; selection is disjoint.
    arithmetic, selected = workspace[:-1], workspace[-1:]

    if shared_inverse:
        circuit.append(_build_coordinates(parameters, inverse=inverse),
                       A, base, pair, target, scalar, direction, enable, arithmetic, feedback)
        circuit.freeze()
        return circuit

    def swap_outputs():
        for a, b in zip(target[:n], target[n:]):
            circuit.cx(a, b)
            circuit.ccx(scalar[0], b, a)
            circuit.cx(a, b)

    # Internal order is (D,H), where D=2U for bit 0 and D=2V for bit 1.
    # Conjugate by a swap to expose (D,H) or (H,D), also during erasure.
    if not terminal:
        swap_outputs()
    for addition in ((True, False) if inverse else (False, True)):
        coordinate_circuit = _build_ladder_output(parameters, addition=addition, inverse=inverse)
        if terminal:
            # D writes only for bit 0, H only for bit 1. Formulas may still
            # run on the other branch, but must preserve its occupied target.
            if not addition:
                circuit.x(scalar[0])
            circuit.ccx(enable[0], scalar[0], selected[0])
            if not addition:
                circuit.x(scalar[0])
            circuit.append(coordinate_circuit, A, base, pair, target, scalar, direction,
                           selected, arithmetic, feedback)
            if not addition:
                circuit.x(scalar[0])
            circuit.ccx(enable[0], scalar[0], selected[0])
            if not addition:
                circuit.x(scalar[0])
        else:
            destination = target[n:] if addition else target[:n]
            circuit.append(coordinate_circuit, A, base, pair, destination, scalar, direction,
                           enable, arithmetic, feedback)
    if not terminal:
        swap_outputs()
    circuit.freeze()
    return circuit



def _build_ladder_output(parameters: Parameters, *, addition: bool,
                         inverse: bool = False) -> Circuit:
    """Ports (A,base,pair,target,scalar,direction,enable,workspace,feedback).

    Write one compact coordinate to an n-bit zero target, or erase it with
    inverse=True. Addition writes U+V; doubling writes 2U for scalar=0 and
    2V for scalar=1. Base and pair use A_d=(-1)^direction A coordinates.
    Preserve every input and clear workspace. Disabled branches must preserve
    ANY target, including a result written by the other terminal branch.

    Workspace has workspace_bits(parameters) qubits. Feedback has n bits.
    First three words are X,Z,t; remaining bits hold EEA history and controls.
    Compute denominator first,
    borrowing the still-empty X for formula temporaries, then numerator.
    For normalization, make Z safe, run EEA in place on Z with t/history,
    multiply X*Z directly into target, then reverse EEA and restore Z.
    Keep EEA history live across multiplication; borrow only proven-zero
    temporary bits for its helpers. No separate clean-inverse word u.

    Clear X,Z,t by reversing formulas after the output write. Reverse mode
    uses explicit reverse primitives, not inverse() on measured arithmetic.
    Handle base infinity, base order two, and zero denominators; infinity is
    encoded by p. Valid adjacent pairs are the arithmetic input promise.
    """
    return build_output(parameters, addition=addition, inverse=inverse)
