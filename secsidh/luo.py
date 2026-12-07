"""Luo primitives lowered to executable Qarton gates, including feedback."""
from functools import lru_cache
from contextvars import ContextVar

_resource_eea = ContextVar("resource_eea", default=None)

from qarton.circuit import Circuit, qc_reg_from_bits
from qarton.binary_operations import MCXWithBorrowedBits
from .gates import _borrowed_mcx
from qarton.circuit import basic_gates as bg
from qarton.circuit.circuit import BasicOperation, ControlledOperation
from qarton.circuit.util import IntIntervalTuple
from qiskit import QuantumCircuit

from .vendor.luo import quadratic_modular_arithmetic as ar
from .vendor.luo import under1000_eea_shared_s835_fastdual_wrapped as ee


def history_bits(p):
    return ee.shared_eea_layout(p.bit_length(), p=p).s_qubits


def _append(circuit, gate, wires, conditions=()):
    targets = IntIntervalTuple.from_iterable(wires)
    circuit.append_operation(ControlledOperation(gate, targets, tuple(conditions), 1)
                             if conditions else BasicOperation(gate, targets))


class _Compiler:
    def __init__(self, circuit_factory=Circuit):
        self.circuit_factory = circuit_factory
        self.cache = {}
        self.builders = {}

    def compile(self, source, controlled=False):
        key = (id(source), controlled)
        if key in self.cache:
            return self.cache[key][1]
        nq, nc = source.num_qubits, source.num_clbits
        control, spare = nq, nq + int(controlled)
        width = spare + 1
        circuit = self.circuit_factory()
        circuit.add_input_output(width)
        circuit.add_input_output(nc, classical=True)
        qmap = dict(zip(source.qubits, range(nq)))
        cmap = dict(zip(source.clbits, range(width, width + nc)))
        gates = {'x': bg.X_GATE, 'cx': bg.CX_GATE, 'ccx': bg.CCX_GATE,
                 'h': bg.H_GATE, 'z': bg.Z_GATE, 'cz': bg.CZ_GATE,
                 'ccz': bg.CCZ_GATE, 'swap': bg.SWAP_GATE}

        def emit(name, wires, conditions=()):
            if controlled and name in ('x', 'cx', 'ccx', 'mcx'):
                if conditions:
                    raise NotImplementedError('Conditioned non-phase Luo gate')
                mcx((control, *wires[:-1]), wires[-1])
            elif name == 'mcx':
                mcx(wires[:-1], wires[-1])
            elif controlled and name in ('z', 'cz'):
                _append(circuit, bg.CZ_GATE if name == 'z' else bg.CCZ_GATE,
                        (control, *wires), conditions)
            elif controlled and name == 'swap':
                a, b = wires
                _append(circuit, bg.CX_GATE, (a, b), conditions)
                _append(circuit, bg.CCX_GATE, (control, b, a), conditions)
                _append(circuit, bg.CX_GATE, (a, b), conditions)
            elif controlled and name == 'ccz':
                raise NotImplementedError('Controlled CCZ')
            else:
                # Luo's H/measurement/reset ancilla gadgets remain unconditional;
                # only their data gates and phase corrections acquire control.
                _append(circuit, gates[name], wires, conditions)

        def mcx(controls, target):
            if len(controls) <= 2:
                _append(circuit, (bg.X_GATE, bg.CX_GATE, bg.CCX_GATE)[len(controls)], (*controls, target))
            else:
                # These wires need not be zero: the exact borrowed-bit circuit
                # restores them, including when entangled with other registers.
                occupied = {*controls, target}
                borrowed = tuple(q for q in range(width) if q not in occupied)[:len(controls)-2]
                if len(borrowed) == len(controls)-2:
                    _append(circuit, MCXWithBorrowedBits(len(controls)),
                            (*controls, target, *borrowed))
                else:
                    _append(circuit, _borrowed_mcx(len(controls)), (*controls, target, spare))

        # A counting sink can aggregate repeated fixed-arity gates in this
        # definition; emit still applies the exact same lowering/control rule.
        frequencies = source.count_ops() if hasattr(circuit, 'multiplicity') else None
        counted = set()
        items = list(source.data)
        i = 0
        while i < len(items):
            item = items[i]
            i += 1
            op = item.operation
            name = op.name
            if frequencies is not None and name in gates:
                if name in counted:
                    continue
                counted.add(name)
                circuit.multiplicity = frequencies[name]
            qs = tuple(qmap[q] for q in item.qubits)
            cs = tuple(cmap[c] for c in item.clbits)
            if name in ('id', 'barrier'):
                continue
            if name == 'measure':
                if i == len(items) or items[i].operation.name != 'reset' or items[i].qubits != item.qubits:
                    raise ValueError('Luo measurement must be followed by reset')
                _append(circuit, bg.MSR, (*qs, *cs))
                i += 1
            elif name == 'if_else':
                bit, value = op.condition
                if value != 1 or len(op.blocks) != 1 or bit not in cmap:
                    raise NotImplementedError('Unsupported Luo feedback condition')
                block = op.blocks[0]
                bmap = dict(zip(block.qubits, qs))
                for inner in block.data:
                    if inner.operation.name not in ('z', 'cz', 'ccz'):
                        raise NotImplementedError('Non-phase feedback')
                    emit(inner.operation.name, tuple(bmap[q] for q in inner.qubits), (cmap[bit],))
            elif name in gates or name == 'mcx':
                emit(name, qs)
                if frequencies is not None:
                    circuit.multiplicity = 1
            elif getattr(op, '_lazy_builder', None) is not None or op.definition is not None:
                builder = getattr(op, '_lazy_builder', None)
                builder_key = (builder, controlled)
                if builder is not None and builder_key in self.builders:
                    child = self.builders[builder_key]
                else:
                    child = self.compile(op.definition, controlled)
                    if builder is not None:
                        self.builders[builder_key] = child
                _append(circuit, child, (*qs, *((control,) if controlled else ()), spare, *cs))
            else:
                raise NotImplementedError(f'Unsupported Luo instruction: {name}')
        if float(source.global_phase):
            if controlled:
                _append(circuit, bg.Phase(float(source.global_phase)), (control,))
            else:
                _append(circuit, bg.GPhase(float(source.global_phase)), ())
        # Internal diagnostic instance-name indices grow quadratically across
        # the EEA DAG. Keep the executable graph and exact class/gate counters.
        circuit._sub_circuits_counter._count_by_name.clear()
        circuit.freeze()
        self.cache[key] = (source, circuit)
        return circuit


def primitive(kind, n, p, inverse=False, value=0, controlled=False):
    """One quantum port (native wires, optional control, dirty bit), feedback.

    Native order: mul=(x,y,out,aux5); square=(x,out,aux6);
    add=(control,x,out,aux5); const/neg=(control,out,dirty_word,aux4);
    double=(out,dirty_word,aux4); eea=(out,work,history).
    """
    resource_builder = _resource_eea.get()
    if kind == 'eea' and resource_builder is not None:
        return resource_builder(p, inverse, controlled)
    return _primitive(kind, n, p, inverse, value, controlled)


@lru_cache(maxsize=128)
def _primitive(kind, n, p, inverse=False, value=0, controlled=False):
    if kind in ('mul','square'):
        return _product(kind,n,p,inverse,controlled)
    if kind == 'add':
        gate = (ar.ctrl_sub_modp_instruction if inverse else ar.ctrl_add_modp_instruction)(n, p)
    elif kind == 'const':
        gate = ar.add_const_modp_instruction(n, p, -value if inverse else value, controlled=True)
    elif kind == 'neg':
        gate = ar.neg_modp_instruction(n, p, controlled=True)
    elif kind == 'eea':
        gate = (ee.eea_inverse_shared_instruction if inverse else ee.eea_forward_shared_instruction)(p.bit_length(), p)
    elif kind == 'double':
        source = QuantumCircuit(2*n + 4, n)
        (ar.append_halve_modp_quadratic if inverse else ar.append_dbl_modp_quadratic)(
            source, list(range(n)), list(range(n, 2*n)), list(range(2*n, 2*n+4)), list(range(n)), p=p)
        return _Compiler().compile(source, controlled)
    else:
        raise ValueError(kind)
    source = QuantumCircuit(gate.num_qubits, gate.num_clbits)
    source.append(gate, source.qubits, source.clbits)
    return _Compiler().compile(source, controlled)


def _product(kind,n,p,inverse,controlled):
    """Exactly Luo's dbladd loop, with shared add/double gate definitions."""
    square = kind == 'square'
    native = 2*n+6 if square else 3*n+5
    c = Circuit()
    wires = c.add_input_output(native + int(controlled) + 1)
    feedback = c.add_input_output(n,classical=True)
    x = wires[:n]
    y = x if square else wires[n:2*n]
    out = wires[n:2*n] if square else wires[2*n:3*n]
    aux = wires[2*n:2*n+6] if square else wires[3*n:3*n+5]
    helpers = aux[1:] if square else aux
    external = (wires[native],) if controlled else ()
    borrowed = (wires[-1],)
    addition = primitive('add',n,p,inverse,controlled=controlled)
    doubling = primitive('double',n,p,inverse,controlled=controlled)

    def double():
        c.append(doubling,qc_reg_from_bits(out,y,helpers[:4],*external,borrowed),feedback)

    for i in (range(n) if inverse else reversed(range(n))):
        if not inverse and i != n-1:
            double()
        control = aux[0] if square else x[i]
        if square:
            if controlled: c.ccx(external[0],x[i],control)
            else: c.cx(x[i],control)
        c.append(addition,qc_reg_from_bits(control,y,out,helpers,*external,borrowed),feedback)
        if square:
            if controlled: c.ccx(external[0],x[i],control)
            else: c.cx(x[i],control)
        if inverse and i != n-1:
            double()
    c.freeze()
    return c
