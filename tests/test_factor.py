"""Validate public factor rows and execute table/root Qarton gates."""

from dataclasses import replace
from math import sqrt
import unittest

from qarton.circuit import BitVector, Circuit, QuantumSimulator

from secsidh.parameters import Parameters
from secsidh.cofactor import _build_factor_bit, _build_root_pair, _validate_factor_rows


def parameters():
    return Parameters(419, (3, 5, 7), 1, 9, ((10, 14), (7, 12), (5, 12)), 4, 16, 0, 0)


def query_state(index, scalar, borrowed, width=2):
    return (BitVector.from_int(index, width), BitVector(scalar), BitVector(borrowed))


class FactorTests(unittest.TestCase):
    def test_table_bits_and_erasure(self):
        params = parameters()
        for factor in range(2):
            for bit in range(4):
                circuit = _build_factor_bit(params, factor, bit)
                self.assertEqual(circuit.nbr_qubits(), 4)
                self.assertEqual(circuit.nbr_cbits(), 0)
                for index in range(4):
                    digit = (int(f'{params.factor_rows[index][factor]:04b}'[bit])
                             if index < 3 else 0)
                    for scalar in (0, 1):
                        for borrowed in (0, 1):
                            source = query_state(index, scalar, borrowed)
                            target = query_state(index, scalar ^ digit, borrowed)
                            self.assertEqual(circuit.simulate_state(source), {target: 1})
                            self.assertEqual(circuit.inverse().simulate_state(target), {source: 1})

    def test_query_with_coherent_degree_and_borrowed_bit(self):
        degrees = (3, 5, 7, 11, 13)
        rows = tuple((60060 // ell,) for ell in degrees)
        params = Parameters(60059, degrees, 1, 16, rows, 15, 16, 0, 0)
        circuit = _build_factor_bit(params, 0, 3)
        self.assertEqual(circuit.nbr_qubits(), 5)
        source, expected = {}, {}
        for index in range(8):
            digit = int(f'{rows[index][0]:015b}'[3]) if index < 5 else 0
            for scalar in (0, 1):
                for borrowed in (0, 1):
                    amplitude = (1j ** (index + scalar + borrowed)) / sqrt(32)
                    source[query_state(index, scalar, borrowed, 3)] = amplitude
                    expected[query_state(index, scalar ^ digit, borrowed, 3)] = amplitude
        actual = QuantumSimulator(circuit).simulate_state(source)
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            self.assertLess(abs(actual[key] - expected[key]), 1e-12)

    def test_root_pair_and_inverse(self):
        params = replace(parameters(), p=11, word_bits=4)
        root = _build_root_pair(params)
        self.assertEqual(root.nbr_qubits(), 13)
        self.assertEqual(root.nbr_cbits(), 0)
        for base in range(16):
            for enabled in (0, 1):
                source = (BitVector.from_int(base, 4), BitVector.from_int(0, 8), BitVector(enabled))
                pair = 11 | (base << 4) if enabled else 0
                target = (source[0], BitVector.from_int(pair, 8), source[2])
                self.assertEqual(root.simulate_state(source), {target: 1})
                self.assertEqual(root.inverse().simulate_state(target), {source: 1})

    def test_root_pair_shared_slots_and_superposition(self):
        root = _build_root_pair(replace(parameters(), p=11, word_bits=4))
        circuit = Circuit()
        pool = circuit.add_input_output(16)
        enable = circuit.add_input_output(1)
        circuit.append(root, pool[4:8], pool[8:16], enable)
        circuit.freeze()
        self.assertEqual(circuit.nbr_qubits(), 17)
        source, expected = {}, {}
        for base, enabled, amplitude in ((2, 1, 0.5), (11, 1, -0.5),
                                         (7, 0, 0.5j), (0, 0, -0.5j)):
            word = 9 | (base << 4)  # unrelated low word stays live
            result = word | ((11 | (base << 4)) << 8) if enabled else word
            source[BitVector.from_int(word, 16), BitVector(enabled)] = amplitude
            expected[BitVector.from_int(result, 16), BitVector(enabled)] = amplitude
        self.assertEqual(QuantumSimulator(circuit).simulate_state(source), expected)

    def test_factor_validation_and_one_padding(self):
        params = parameters()
        self.assertEqual(_validate_factor_rows(params), 2)
        self.assertEqual(_validate_factor_rows(replace(
            params, factor_rows=tuple(row + (1,) for row in params.factor_rows))), 3)
        invalid = (
            replace(params, word_bits=8), replace(params, factor_bits=0),
            replace(params, factor_rows=()), replace(params, factor_rows=((), (), ())),
            replace(params, factor_rows=((10, 14, 1), (7, 12), (5, 12))),
            replace(params, factor_rows=((10, 0), (7, 12), (5, 12))),
            replace(params, factor_rows=((10, 16), (7, 12), (5, 12))),
            replace(params, factor_rows=((10, 13), (7, 12), (5, 12))),
            replace(params, degrees=(3, 5, 11)),
        )
        for value in invalid:
            with self.assertRaises(ValueError):
                _validate_factor_rows(value)
        for factor, bit in ((-1, 0), (2, 0), (0, -1), (0, 4)):
            with self.assertRaises(ValueError):
                _build_factor_bit(params, factor, bit)


if __name__ == "__main__":
    unittest.main()
