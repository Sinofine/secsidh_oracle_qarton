"""Exact, bounded-lifetime EEA counting. Resource calls are NOT executable.

Use the same lowering rules as luo.py, but accumulate emitted operations instead
of retaining them. Each native EEA step is discarded after it has been counted.
"""
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
import gc
import hashlib
import json
from pathlib import Path

from qarton.circuit import Circuit
from qarton.circuit.basic_gates import BasicGate
from qiskit import QuantumCircuit
from .luo import _Compiler, _resource_eea, ee


class _Counts:
    """Sink for _Compiler's actual emitted gates; never a simulation circuit."""
    def __init__(self):
        self.gates, self.conditional = Counter(), Counter()
        self.nq = self.nc = 0
        self.multiplicity = 1
        self._sub_circuits_counter = SimpleNamespace(_count_by_name={})

    def add_input_output(self, width, classical=False):
        if classical:
            self.nc += width
        else:
            self.nq += width

    def append_operation(self, op):
        gate = op.op
        if isinstance(gate, BasicGate):
            self.gates[gate.class_name] += self.multiplicity
            if getattr(op, 'controls', ()):
                self.conditional[gate.class_name] += self.multiplicity
            return
        elif isinstance(gate, _Counts):
            total, conditional = gate.gates, gate.conditional
        else:
            from .resources import count
            result = count(gate)
            total, conditional = result['gates'], result['classically_conditional']
        for name, value in total.items():
            self.gates[name] += self.multiplicity * value
        for name, value in (total if getattr(op, 'controls', ()) else conditional).items():
            self.conditional[name] += self.multiplicity * value

    def freeze(self):
        pass

    def result(self):
        return dict(gates=dict(self.gates), classically_conditional=dict(self.conditional),
                    qubits=self.nq, cbits=self.nc)


def eea_counts(p, inverse=False, controlled=False, progress=None):
    """Count the actual wrapper and every scheduled step, including corrections."""
    factory = ee.eea_inverse_shared_instruction if inverse else ee.eea_forward_shared_instruction
    instruction = factory(p.bit_length(), p)
    source = instruction.definition
    total = _Counts()
    total.nq = source.num_qubits + 1 + int(controlled)
    total.nc = source.num_clbits
    pending = source.copy_empty_like()
    pending.global_phase = 0
    chunks = 0
    compiler = _Compiler(circuit_factory=_Counts)
    old_mode = bool(ee.eea.MEASUREMENT_UNCOMPUTE)
    ee.eea.set_measurement_uncompute(True)

    def consume(block):
        nonlocal chunks
        part = compiler.compile(block, controlled)
        total.gates.update(part.gates)
        total.conditional.update(part.conditional)
        chunks += 1

    try:
        for item in source.data:
            op = item.operation
            if op.name.startswith('ALG3_STEP_FASTDUAL_WRAPPED_T'):
                if len(pending.data):
                    consume(pending)
                    pending = source.copy_empty_like()
                    pending.global_phase = 0
                consume(op.definition)
                op.definition = None
                # The author factories cache native definitions, so releasing the
                # converted block alone does not bound construction memory.
                if chunks % 4 == 0:
                    compiler = _Compiler(circuit_factory=_Counts)
                    ee.eea.clear_gate_construction_caches()
                if progress and chunks % 50 == 0:
                    progress(chunks, op.name)
                if chunks % 32 == 0:
                    gc.collect()
            else:
                pending.append(op, item.qubits, item.clbits, copy=False)
        pending.global_phase = source.global_phase
        if len(pending.data) or float(pending.global_phase):
            consume(pending)
    finally:
        ee.eea.set_measurement_uncompute(old_mode)
        ee.forward_eea_shared_definition.cache_clear()
        ee.inverse_eea_shared_definition.cache_clear()
        ee._algorithm3_step_fastdual_gate.cache_clear()
        ee.eea.clear_gate_construction_caches()
    result = total.result()
    result['chunks'] = chunks
    return result


class _NoOperations:
    def __iter__(self):
        raise TypeError('EEA resource call is not executable; build outside resource_calls()')

    def depth(self, *args, **kwargs):
        raise TypeError('Gate counts alone do not specify EEA depth')

    def __len__(self):
        raise TypeError('EEA resource call has counts, not an executable gate list')


class EEAResourceCall(Circuit):
    """Typed analysis-only leaf with a real signature; explicitly rejects execution."""
    def __init__(self, result):
        super().__init__()
        self.resource_result = result
        self.add_input_output(result['qubits'])
        self.add_input_output(result['cbits'], classical=True)
        counter = self._sub_circuits_counter
        counter._count_by_class.update(result['gates'])
        counter._worst_case_gate_count = sum(result['gates'].values())
        self._operations = _NoOperations()
        self._depth_counter = _NoOperations()
        self.freeze()



class _CountOperations(_NoOperations):
    def __init__(self):
        self.counter = _Counts()
        self.children = {}

    def append(self, op):
        if isinstance(op.op, BasicGate):
            self.counter.append_operation(op)
            return
        from .resources import count
        if op.op not in self.children:
            self.children[op.op] = count(op.op)
        child = self.children[op.op]
        times = getattr(op, 'iterations', 1)
        for name, value in child['gates'].items():
            self.counter.gates[name] += times*value
        conditional = child['gates'] if getattr(op, 'controls', ()) else child['classically_conditional']
        for name, value in conditional.items():
            self.counter.conditional[name] += times*value


class _NoDepth(_NoOperations):
    def add_operation(self, *args):
        pass


class ResourceCircuit(Circuit):
    """Normal signature/counter checks, but consume instead of storing operations.

    Qarton's append method still maintains its independent gate counter. Its
    operation list is replaced locally by an accumulator; no global patching.
    """
    __singleton__ = False
    _auto_memoize = False

    def __init__(self):
        super().__init__()
        self._operations = _CountOperations()
        self._depth_counter = _NoDepth()

    @property
    def resource_result(self):
        result = self._operations.counter.result()
        result.update(qubits=self.nbr_qubits(), cbits=self.nbr_cbits())
        return result


@contextmanager
def resource_calls(progress=None, cache_dir=None):
    """Local analysis scope; never populates the executable primitive cache."""
    cache = {}
    folder = Path(cache_dir) if cache_dir is not None else None
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted((root/'vendor'/'luo').glob('*.py')) + [root/'luo.py', root/'gates.py', Path(__file__)]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    fingerprint = digest.hexdigest()
    def build(p, inverse, controlled):
        key = p, inverse, controlled
        if key not in cache:
            identity = hashlib.sha256(repr((fingerprint, key)).encode()).hexdigest()
            path = folder / (identity+'.json') if folder is not None else None
            if path is not None and path.exists():
                result = json.loads(path.read_text())
            else:
                result = eea_counts(p, inverse, controlled, progress)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(result, indent=2)+'\n')
                    temporary.replace(path)
            cache[key] = EEAResourceCall(result)
        return cache[key]
    token = _resource_eea.set(build)
    try:
        yield cache
    finally:
        _resource_eea.reset(token)
