"""Rust gate execution compared with Qarton and independent action outputs."""
from math import sqrt
from dataclasses import replace
import unittest

from qarton.circuit import Circuit, BitVector, QuantumSimulator, ControlledRotationY, qc_reg_from_bits
from secsidh.simulation import RustSimulator, _BINARY
from secsidh.action import build_action
from secsidh.workspace import _workspace_sizes
from test_workspace import PARAMS, classical_image


@unittest.skipUnless(_BINARY.is_file(), 'Build simulator with cargo build --release --offline first')
class SimulationTests(unittest.TestCase):
    def compare(self, actual, expected):
        error=sum(abs(actual.get(s,0)-expected.get(s,0))**2 for s in actual.keys()|expected.keys())
        self.assertLess(error,1e-18)

    def test_wide_gates_phases_and_rotations(self):
        c=Circuit(); q=c.add_input_output(300); feedback=c.add_input_output(100,classical=True)
        c.h(q[299]); c.cx(q[299],q[128]); c.ccx(q[128],q[64],q[200])
        c.cp(.31,q[128],q[200]); c.phase(-.27,q[64]); c.gp(.17)
        c.append(ControlledRotationY(.79),qc_reg_from_bits(q[64],q[200]))
        c.h(q[128]); c.cx(q[0],q[299]); c.cx(q[299],q[0]); c.cx(q[0],q[299])
        c.freeze()
        source={(BitVector.from_int(x,300),BitVector.from_int(1<<99,100)):a
                for x,a in ((0,1/sqrt(3)),(1<<64,1j/sqrt(3)),((1<<299)|1,-1/sqrt(3)))}
        self.compare(RustSimulator(c).simulate_state(source),QuantumSimulator(c).simulate_state(source))

    def test_permutations_across_calls_and_phases(self):
        child=Circuit();r=child.add_input_output(3)
        child.cx(r[0],r[1]);child.ccx(r[0],r[1],r[2]);child.x(r[0]);child.freeze()
        c=Circuit();q=c.add_input_output(4)
        for i in range(100):
            c.append(child,q[:3])
            c.cx(q[2],q[3])
        c.h(q[3]);c.phase(.31,q[3])
        for i in range(40):
            c.append(child,q[:3])
        c.freeze()
        source={BitVector.from_int(x,4):1j**x/2 for x in range(4)}
        self.compare(RustSimulator(c).simulate_state(source),QuantumSimulator(c).simulate_state(source))

    def test_measurement_feedback_preserves_coherence(self):
        # A measured temporary AND, erased by H/MSR and conditional CZ.
        from qarton.circuit import basic_gates as bg
        from qarton.circuit.circuit import ControlledOperation
        from qarton.circuit.util import IntIntervalTuple
        c=Circuit();q=c.add_input_output(3);cb=c.add_input_output(70,classical=True)
        c.ccx(q[0],q[1],q[2]);c.h(q[2]);c.msr(q[2],cb[69])
        c.append_operation(ControlledOperation(bg.CZ_GATE,
            IntIntervalTuple.from_iterable((q[0].position,q[1].position)),(cb[69].position,),1))
        c.freeze()
        source={(BitVector.from_int(x,3),BitVector.from_int(0,70)):1j**x/2 for x in range(4)}
        expected={s[0]:a for s,a in source.items()}
        outcomes=set()
        for seed in range(8):
            simulator=RustSimulator(c,seed=seed)
            result=simulator.simulate_state(source)
            self.compare({s[0]:a for s,a in result.items()},expected)
            outcomes.update(s[1].to_int() for s in result)
        self.assertEqual(outcomes,{0,1<<69})

    def test_state_limit_and_classical_input_errors(self):
        c=Circuit();q=c.add_input_output(2);c.add_input_output(1,classical=True)
        c.h(q[0]);c.freeze()
        zero=(BitVector.from_int(0,2),BitVector.from_int(0,1))
        with self.assertRaisesRegex(RuntimeError,'state limit'):
            RustSimulator(c,max_states=1).simulate_state({zero:1})
        other=(zero[0],BitVector.from_int(1,1))
        with self.assertRaisesRegex(ValueError,'Classical inputs'):
            RustSimulator(c).simulate_state({zero:1/sqrt(2),other:1/sqrt(2)})

    def test_full_action(self):
        self.check_action(PARAMS)

    def test_full_action_with_shared_inverse(self):
        self.check_action(replace(PARAMS, word_bits=6, cofactor_words=16))

    def check_action(self, parameters):
        c=build_action(parameters)
        n=parameters.word_bits
        scratch,feedback=_workspace_sizes(parameters)
        source={}; expected={}
        for j,e in enumerate((0,1,-1)):
            src=tuple(BitVector.from_int(v,w) for v,w in
                ((abs(e)|((e<0)<<1),2),(5,n),(0,n+3+scratch),(0,feedback),(0,2*(n+1))))
            amp=1j**j/sqrt(3); source[src]=amp
            a=5 if e==0 else classical_image(5,int(e<0))
            expected[(src[0],BitVector.from_int(a,n),src[2],src[4])]=amp
        simulator=RustSimulator(c,seed=421)
        actual=simulator.simulate_state(source)
        self.compare({(s[0],s[1],s[2],s[4]):a for s,a in actual.items()},expected)
        print('\nRust full action:',simulator.stats,flush=True)


if __name__=='__main__':
    unittest.main()
