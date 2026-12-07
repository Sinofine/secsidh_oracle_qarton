"""Native Luo gates checked against independent affine group arithmetic."""
from dataclasses import replace
from math import sqrt
import random
import unittest

from qarton.circuit import BitVector, QuantumSimulator
from secsidh.parameters import Parameters
from secsidh.ladder import _build_ladder_output, _build_ladder_step
from secsidh.ladder import workspace_bits


def add(P, Q, a, p):
    if P is None:
        return Q
    if Q is None:
        return P
    x, y = P
    u, v = Q
    if x == u and (y + v) % p == 0:
        return None
    slope = ((3*x*x + 2*a*x + 1) * pow(2*y, -1, p) if P == Q
             else (v-y) * pow(u-x, -1, p)) % p
    z = (slope*slope - a - x - u) % p
    return z, (slope*(x-z)-y) % p


def coordinate(P, p):
    return p if P is None else P[0]


def cases():
    p, a = 11, 5
    points = [(x,y) for x in range(p) for y in range(1,p)
              if y*y % p == (x*x*x+a*x*x+x) % p]
    base = points[-1]
    U = base
    V = add(U, base, a, p)
    for direction in (0, 1):
        # Signed curve coefficient is a in both cases, exercising A -> -A.
        A = a if direction == 0 else -a % p
        for bit in (0, 1):
            yield A, base, U, V, bit, direction, 1, 0
    yield a, base, None, base, 0, 0, 1, 0
    yield a, base, None, base, 1, 0, 1, 0
    yield a, base, U, V, 1, 0, 0, 7
    yield a, (0,0), None, (0,0), 0, 0, 1, 0
    yield a, (0,0), (0,0), None, 1, 0, 1, 0
    yield a, None, None, None, 1, 0, 1, 0


class LadderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = Parameters(11, (3,), 1, 5, ((4,),), 3, 16, 0, 0)

    def states(self, terminal=None, addition=False, shared=False):
        n, p = self.params.word_bits, self.params.p
        source, expected = {}, {}
        rows = list(cases())
        w = workspace_bits(self.params, shared_inverse=shared) + (terminal is not None)
        for j, (A, P, U, V, bit, direction, enabled, initial) in enumerate(rows):
            a = A if not direction else -A % p
            D = add(V, V, a, p) if bit else add(U, U, a, p)
            H = add(U, V, a, p)
            if terminal is None:
                result = coordinate(H if addition else D, p)
                width = n
            else:
                left, right = (H,D) if bit else (D,H)
                result = coordinate(left,p)
                width = n if terminal else 2*n
                if not terminal:
                    result |= coordinate(right,p) << n
            values = [(A,n),(coordinate(P,p),n),
                      (coordinate(U,p) | (coordinate(V,p)<<n),2*n),
                      (initial,width),(bit,1),(direction,1),(enabled,1),(0,w),(0,n)]
            src = tuple(BitVector.from_int(v,k) for v,k in values)
            out = (*src[:3],BitVector.from_int(result if enabled else initial,width),*src[4:-1])
            amp = 1j**j/sqrt(len(rows))
            source[src] = amp
            expected[out] = amp
        return source, expected

    def check(self, circuit, source, expected):
        result = QuantumSimulator(circuit).simulate_state(source)
        # Reusable classical feedback need not be zero. Every sampled transcript
        # must give the same quantum state, including relative phases.
        quantum = {state[:-1]: amp for state,amp in result.items()}
        self.assertEqual(len(quantum),len(result))
        self.assertEqual(quantum.keys(),expected.keys())
        for state in expected:
            self.assertLess(abs(quantum[state]-expected[state]),1e-10)

    def test_coordinate_outputs_and_clean_work(self):
        for addition in (False, True):
            c = _build_ladder_output(self.params,addition=addition)
            source, expected = self.states(addition=addition)
            random.seed(41 + addition)
            self.check(c,source,expected)

    def test_pair_and_terminal_forward_and_explicit_erase(self):
        for terminal in (False,True):
            forward = _build_ladder_step(self.params,terminal=terminal)
            inverse = _build_ladder_step(self.params,terminal=terminal,inverse=True)
            source, expected = self.states(terminal=terminal)
            random.seed(90 + terminal)
            self.check(forward,source,expected)
            # Feed the mathematical result into the inverse independently.
            erase_input = {(*state,BitVector.from_int(0,self.params.word_bits)): amp
                           for state,amp in expected.items()}
            self.check(inverse,erase_input,{state[:-1]:amp for state,amp in source.items()})

    def test_zero_flag_reuses_high_bit(self):
        original = self.params
        self.params = replace(original, word_bits=6)
        try:
            # Width five needs t[:5] for helpers; width six has one spare bit.
            self.assertEqual(workspace_bits(self.params), workspace_bits(original) + 2)
            self.test_coordinate_outputs_and_clean_work()
            self.test_pair_and_terminal_forward_and_explicit_erase()
        finally:
            self.params = original

    def test_shared_inverse_pair(self):
        original = self.params
        try:
            for n in (5, 6):
                self.params = replace(original, word_bits=n)
                source, expected = self.states(terminal=False, shared=True)
                for inverse in (False, True):
                    with self.subTest(n=n, inverse=inverse):
                        c = _build_ladder_step(self.params, terminal=False,
                                               inverse=inverse, shared_inverse=True)
                        start = {(*s, BitVector.from_int(0,n)):a for s,a in expected.items()} if inverse else source
                        wanted = {s[:-1]:a for s,a in source.items()} if inverse else expected
                        self.check(c, start, wanted)
        finally:
            self.params = original

    def test_workspace_preconditions(self):
        with self.assertRaises(ValueError):
            workspace_bits(replace(self.params,word_bits=4))
        with self.assertRaises(ValueError):
            workspace_bits(replace(self.params,p=12))


if __name__ == '__main__':
    unittest.main()
