"""Export actual Qarton gates to the standalone Rust sparse simulator."""
from math import pi
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from qarton.circuit import basic_gates as bg
from qarton.circuit.bit_vector import BitVector
from qarton.circuit.circuit import BasicOperation, ControlledOperation, IteratedOperation

_BINARY = Path(__file__).resolve().parents[1] / 'simulator/target/release/secsidh-sim'


def export(circuit, path):
    """Preserve shared subcircuits; reject unsupported gates instead of using dummies."""
    ids, nodes = {}, []
    named = {
        bg.X_GATE: ('x', 0), bg.CX_GATE: ('x', 0), bg.CCX_GATE: ('x', 0),
        bg.SWAP_GATE: ('swap', 0), bg.H_GATE: ('h', 0), bg.MSR: ('msr', 0),
        bg.Z_GATE: ('phase', pi), bg.CZ_GATE: ('phase', pi), bg.CCZ_GATE: ('phase', pi),
        bg.S_GATE: ('phase', pi/2), bg.SDG_GATE: ('phase', -pi/2),
        bg.T_GATE: ('phase', pi/4), bg.TDG_GATE: ('phase', -pi/4),
        bg.FLIP_PHASE_GATE: ('phase', pi),
    }

    def visit(c):
        if id(c) in ids:
            return ids[id(c)]
        index = len(nodes)
        ids[id(c)] = index
        nodes.append(None)
        ops = []
        for item in c.iterate_operations():
            if not isinstance(item, (BasicOperation, ControlledOperation, IteratedOperation)):
                raise NotImplementedError(type(item))
            gate, targets = item.op, tuple(item.targets)
            controls = tuple(getattr(item, 'controls', ()))
            repeats = getattr(item, 'iterations', 1)
            child = 0
            if isinstance(gate, (bg.Phase, bg.CPhase, bg.GPhase)):
                kind, angle = 'phase', gate.phi
                if isinstance(gate, bg.GPhase):
                    targets = ()
            elif isinstance(gate, bg.NamedBasicGate):
                if gate not in named:
                    raise NotImplementedError(f'Unsupported gate: {gate}')
                kind, angle = named[gate]
                if gate == bg.FLIP_PHASE_GATE:
                    targets = ()
            elif hasattr(gate, 'iterate_operations'):
                kind, angle, child = 'call', 0, visit(gate)
            else:
                raise NotImplementedError(f'Unsupported operation: {gate}')
            ops.append((kind, angle, child, repeats, targets, controls))
        nodes[index] = (c.nbr_qubits()+c.nbr_cbits(), ops)
        return index

    root = visit(circuit)
    with Path(path).open('w') as stream:
        stream.write(f'SECSIDH_DAG_1 {len(nodes)} {root}\n')
        for width, ops in nodes:
            stream.write(f'{width} {len(ops)}\n')
            for kind, angle, child, repeats, targets, controls in ops:
                fields = (kind, format(angle, '.17g'), child, repeats,
                          len(targets), *targets, len(controls), *controls)
                stream.write(' '.join(map(str, fields))+'\n')
    return {'nodes': len(nodes), 'stored_operations': sum(len(ops) for _, ops in nodes)}


def _words(value, width):
    return [(value >> i) & ((1 << 64)-1) for i in range(0, width, 64)]


class RustSimulator:
    """Same structured input/output as QuantumSimulator; one measurement trajectory.

    Build once with `cargo build --release --offline --manifest-path simulator/Cargo.toml`.
    Classical input must be definite, not entangled with the quantum input.
    `stats` describes the last call; compilation is never hidden in simulation.
    """
    def __init__(self, circuit, *, seed=0, max_states=1_000_000, binary=None):
        self.circuit, self.seed, self.max_states = circuit, seed, max_states
        self.binary = Path(binary) if binary is not None else _BINARY
        self.stats = {}

    def simulate_state(self, source):
        if not self.binary.is_file():
            raise FileNotFoundError(f'Build the Rust simulator first: {self.binary}')
        if not source:
            raise ValueError('Nonempty input required')
        nq, nc = self.circuit.nbr_qubits(), self.circuit.nbr_cbits()
        packed = [(self.circuit.sig.input_to_bit_list(s).to_int(), complex(a))
                  for s, a in source.items()]
        classical = {value >> nq for value, _ in packed}
        if len(classical) != 1:
            raise ValueError('Classical inputs must be definite across branches')
        cb = classical.pop()
        with TemporaryDirectory(prefix='secsidh-sim-') as tmp:
            graph, initial, result = (Path(tmp)/name for name in ('graph', 'input', 'output'))
            start = perf_counter()
            self.stats = export(self.circuit, graph)
            self.stats['export_seconds'] = perf_counter()-start
            with initial.open('w') as stream:
                stream.write(f'SECSIDH_STATE_1 {nq} {nc} {len(packed)}\n')
                stream.write(' '.join(map(str, _words(cb, nc)))+'\n')
                for value, amp in packed:
                    stream.write(' '.join(map(str, _words(value & ((1 << nq)-1), nq)))+
                                 f' {amp.real:.17g} {amp.imag:.17g}\n')
            process = subprocess.run(
                [str(self.binary), str(graph), str(initial), str(result),
                 str(self.seed), str(self.max_states)], capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(process.stderr.strip() or 'Rust simulator failed')
            tokens = iter(result.read_text().split())
            if next(tokens) != 'SECSIDH_RESULT_1':
                raise ValueError('Unexpected simulator output format')
            if (int(next(tokens)), int(next(tokens))) != (nq, nc):
                raise ValueError('Unexpected simulator output width')
            count = int(next(tokens))
            for key in ('gates', 'measurements', 'peak_states'):
                self.stats[key] = int(next(tokens))
            for key in ('discarded_weight', 'load_seconds', 'execution_seconds'):
                self.stats[key] = float(next(tokens))
            cb = sum(int(next(tokens)) << i for i in range(0, nc, 64))
            output = {}
            for _ in range(count):
                q = sum(int(next(tokens)) << i for i in range(0, nq, 64))
                amp = complex(float(next(tokens)), float(next(tokens)))
                bits = BitVector.from_int(q | (cb << nq), nq+nc)
                output[self.circuit.sig.bit_list_to_output(bits)] = amp
            if next(tokens, None) is not None:
                raise ValueError('Trailing simulator output')
            return output
