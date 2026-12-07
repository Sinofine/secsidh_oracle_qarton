"""Complete scheduled cofactor gates, checked against affine multiplication."""
from math import sqrt
import random
import unittest

from qarton.circuit import BitVector, Circuit, QuantumSimulator
from secsidh.parameters import Parameters
from secsidh.cofactor import _build_cofactor, workspace_bits
from test_ladder import add, coordinate


class CofactorTests(unittest.TestCase):
    def test_two_factor_chain_and_explicit_erasure(self):
        self.check_chain(12)

    def test_mixed_shared_inverse_chain(self):
        from unittest.mock import patch
        from secsidh.ladder import _build_ladder_step
        with patch('secsidh.cofactor._build_ladder_step', wraps=_build_ladder_step) as build:
            self.check_chain(16)
        modes = {call.kwargs['shared_inverse'] for call in build.call_args_list}
        self.assertEqual(modes, {False, True})

    def check_chain(self, words):
        params = Parameters(11, (3,), 1, 5, ((2,2),), 2, words, 0, 0)
        n, p, a = 5, 11, 5
        points = [(x,y) for x in range(1,p) for y in range(1,p)
                  if y*y % p == (x*x*x+a*x*x+x) % p]
        # Nontrivial points, both directions, infinity result and disabled Q.
        rows = [(points[-1],0,1,0),(points[0],1,1,0),((0,0),0,1,0),
                (points[-1],1,0,7)]
        source, expected = {}, {}
        for j,(P,direction,enabled,initial) in enumerate(rows):
            result = None
            for _ in range(4):
                result = add(result,P,a,p)
            A = a if direction == 0 else -a % p
            input_x = P[0]  # Candidate coordinates are already on A_d.
            values = [(A,n),(input_x,n),(initial,n),(0,1),(direction,1),
                      (enabled,1),(0,workspace_bits(params)),(0,n)]
            src = tuple(BitVector.from_int(v,w) for v,w in values)
            out = (*src[:2],BitVector.from_int(coordinate(result,p) if enabled else initial,n),*src[3:-1])
            source[src] = 1j**j/sqrt(len(rows))
            expected[out] = source[src]

        for inverse in (False,True):
            child = _build_cofactor(params,inverse=inverse)
            self.assertEqual(child.nbr_qubits(),105 + (words-12)*5)
            # Connect it to a larger parent workspace, retaining unrelated data.
            parent = Circuit()
            widths = (n,n,n,1,1,1,workspace_bits(params))
            regs = [parent.add_input_output(w) for w in widths]
            extra = parent.add_input_output(3)
            feedback = parent.add_input_output(n,classical=True)
            parent.append(child,*regs,feedback)
            parent.freeze()
            start = ({(*s,BitVector.from_int(0,n)):amp for s,amp in expected.items()}
                     if inverse else source)
            wanted = {s[:-1]:amp for s,amp in source.items()} if inverse else expected
            start = {(*s[:-1],BitVector.from_int(5,3),s[-1]):amp for s,amp in start.items()}
            wanted = {(*s,BitVector.from_int(5,3)):amp for s,amp in wanted.items()}
            random.seed(110+inverse)
            actual = QuantumSimulator(parent).simulate_state(start)
            quantum = {s[:-1]:amp for s,amp in actual.items()}
            self.assertEqual(len(quantum),len(actual))
            self.assertEqual(quantum.keys(),wanted.keys())
            for s in wanted:
                self.assertLess(abs(quantum[s]-wanted[s]),1e-10)


if __name__ == '__main__':
    unittest.main()
