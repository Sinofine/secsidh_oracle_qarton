"""Borrow existing data wires without changing their state or relative phase."""
from math import sqrt
import unittest

from qiskit import QuantumCircuit
from qarton.circuit import BitVector, QuantumSimulator
from secsidh.luo import _Compiler
from secsidh.resources import count


class LuoLoweringTests(unittest.TestCase):
    def test_dirty_wires_and_external_control(self):
        # The first case has enough dirty wires; the second needs the fallback.
        for controls, target, width in (((4, 1, 6, 2), 0, 7),
                                        ((5, 3, 1, 4, 0), 2, 6)):
            source = QuantumCircuit(width)
            source.mcx(list(controls), target)
            for controlled in (False, True):
                with self.subTest(controls=controls, controlled=controlled):
                    circuit = _Compiler().compile(source, controlled)
                    n = circuit.nbr_qubits()
                    size = 1 << n
                    norm = sqrt(sum((x+1)**2 for x in range(size)))
                    initial, expected = {}, {}
                    mask = sum(1 << q for q in controls)
                    if controlled:
                        mask |= 1 << width
                    for x in range(size):
                        amplitude = (x+1)*1j**(x % 4)/norm
                        state = (BitVector.from_int(x, n), BitVector.from_int(0, 0))
                        initial[state] = amplitude
                        y = x ^ (1 << target) if x & mask == mask else x
                        expected[(BitVector.from_int(y, n), state[1])] = amplitude
                    actual = QuantumSimulator(circuit).simulate_state(initial)
                    error = sum(abs(actual.get(s, 0)-a)**2 for s, a in expected.items())
                    self.assertLess(error, 1e-18)

    def test_large_mcx_uses_existing_wires(self):
        source = QuantumCircuit(1094)
        source.mcx(list(range(511)), 511)
        circuit = _Compiler().compile(source)
        self.assertEqual(circuit.nbr_qubits(), 1095)
        self.assertEqual(count(circuit)['gates'], {'ccx': 2036})
        # A sparse coherent state also checks the large borrowed register,
        # with nonzero data, both target values and a disabled control branch.
        mask = (1 << 511)-1
        dirty = sum(1 << q for q in range(512, 1095, 2))
        values = (mask, mask | dirty, mask | dirty | (1 << 511), dirty)
        initial, expected = {}, {}
        for i, x in enumerate(values):
            state = (BitVector.from_int(x, 1095), BitVector.from_int(0, 0))
            initial[state] = 1j**i/2
            y = x ^ (1 << 511) if x & mask == mask else x
            expected[(BitVector.from_int(y, 1095), state[1])] = 1j**i/2
        actual = QuantumSimulator(circuit).simulate_state(initial)
        self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
