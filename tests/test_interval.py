"""Gate-level amplitudes, coherent controls and workspace reuse for V."""

from math import sqrt
import unittest

from qarton.circuit import BitVector, Circuit, QuantumSimulator

from secsidh.parameters import Parameters
from secsidh.preparation import _build_interval_state


def parameters(p, n):
    return Parameters(p, (3,), 1, n, (), 1, 0, 0, 0)


def state(x, n, enabled=1, borrowed=0):
    return (BitVector.from_int(x, n), BitVector(enabled), BitVector(0, borrowed))


class IntervalTests(unittest.TestCase):
    def assert_state_close(self, actual, expected):
        for key in actual.keys() | expected.keys():
            self.assertLess(abs(actual.get(key, 0) - expected.get(key, 0)), 1e-12)

    def test_uniform_amplitudes_and_clean_workspace(self):
        # Includes non-prime interval endpoints and power-of-two boundaries.
        for p in range(2, 33):
            n = (p - 1).bit_length()
            circuit = _build_interval_state(parameters(p, n))
            self.assertEqual(circuit.nbr_qubits(), n + 3)
            self.assertEqual(circuit.nbr_cbits(), 0)
            for borrowed in (0, 1):
                expected = {state(x, n, borrowed=borrowed): 1 / sqrt(p - 1)
                            for x in range(1, p)}
                self.assert_state_close(
                    circuit.simulate_state(state(0, n, borrowed=borrowed)), expected)

    def test_disabled_is_identity_on_arbitrary_data(self):
        circuit = _build_interval_state(parameters(11, 4))
        for x in range(16):
            for borrowed in (0, 1):
                source = state(x, 4, 0, borrowed)
                self.assert_state_close(circuit.simulate_state(source), {source: 1})

    def test_coherent_enable_and_borrowed_bit(self):
        circuit = _build_interval_state(parameters(11, 4))
        source = {state(0, 4, 1, 1): 1 / sqrt(2), state(13, 4, 0, 0): 1j / sqrt(2)}
        expected = {state(x, 4, 1, 1): 1 / sqrt(20) for x in range(1, 11)}
        expected[state(13, 4, 0, 0)] = 1j / sqrt(2)
        self.assert_state_close(QuantumSimulator(circuit).simulate_state(source), expected)

    def test_inverse_on_general_superposition(self):
        params = parameters(11, 4)
        forward = _build_interval_state(params)
        backward = _build_interval_state(params, inverse=True)
        source = {state(x, 4, e, b): (1j ** (x + e + b)) / 8
                  for x in range(16) for e in (0, 1) for b in (0, 1)}
        middle = QuantumSimulator(forward).simulate_state(source)
        self.assertAlmostEqual(sum(abs(a)**2 for a in middle.values()), 1, places=12)
        # Keep round trips in one circuit: reloading a rounded intermediate
        # state triggers Qarton's tighter input-normalization check.
        for first, second in ((forward, backward), (backward, forward)):
            combined = Circuit()
            registers = [combined.add_input_output(width) for width in (4, 1, 2)]
            combined.append(first, *registers)
            combined.append(second, *registers)
            combined.freeze()
            self.assert_state_close(QuantumSimulator(combined).simulate_state(source), source)

    def test_parent_workspace_slice_and_extra_leading_bits(self):
        sub = _build_interval_state(parameters(3, 5))
        parent = Circuit()
        P = parent.add_input_output(5)
        enable = parent.add_input_output(1)
        workspace = parent.add_input_output(6)
        parent.append(sub, P, enable, workspace[2:4])
        parent.freeze()
        self.assertEqual(parent.nbr_qubits(), 12)
        work = BitVector.from_int(0b111011, 6)  # zero flag, borrowed=1, other bits live
        source = (BitVector.from_int(0, 5), BitVector(1), work)
        expected = {(BitVector.from_int(x, 5), BitVector(1), work): 1 / sqrt(2)
                    for x in (1, 2)}
        self.assert_state_close(parent.simulate_state(source), expected)

    def test_invalid_interval(self):
        for p, n in ((1, 4), (17, 4), (2, 0)):
            with self.assertRaises(ValueError):
                _build_interval_state(parameters(p, n))


if __name__ == "__main__":
    unittest.main()
