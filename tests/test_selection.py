"""Execute the selector's Qarton gates, including inverse and coherent inputs."""

from itertools import product
import unittest

from qarton.circuit import BitVector, QuantumSimulator

from secsidh.parameters import Parameters
from secsidh.selection import _build_selection


def parameters(count, rounds):
    # Only the number of degrees and round bound enter selection.
    return Parameters(11, tuple(range(count)), rounds, 4, (), 1, 0, 0, 0)


def registers(exponents, rounds, borrowed=0, selected=None):
    h = rounds.bit_length()
    encoded = sum((abs(e) | ((e < 0) << h)) << (i * (h + 1))
                  for i, e in enumerate(exponents))
    index, sign, enable = (0, 0, 0) if selected is None else selected
    widths = (len(exponents) * (h + 1), max(1, (len(exponents) - 1).bit_length()),
              1, 1, h + 3)
    values = (encoded, index, sign, enable, borrowed << (h + 2))
    return tuple(BitVector.from_int(v, n) for v, n in zip(values, widths))


def expected(exponents, iteration):
    # Independent specification: expand the requested sequence of actions.
    actions = [(i, int(e < 0), 1) for i, e in enumerate(exponents)
               for _ in range(abs(e))]
    return actions[iteration] if iteration < len(actions) else (0, 0, 0)


class SelectionTests(unittest.TestCase):
    def check_case(self, circuit, exponents, rounds, iteration, borrowed):
        source = registers(exponents, rounds, borrowed)
        target = registers(exponents, rounds, borrowed, expected(exponents, iteration))
        self.assertEqual(circuit.simulate_state(source), {target: 1 + 0j})
        self.assertEqual(circuit.inverse().simulate_state(target), {source: 1 + 0j})

    def test_exhaustive_small_inputs(self):
        rounds = 3
        for j in range(rounds):
            circuit = _build_selection(parameters(3, rounds), j)
            for exponents in product(range(-rounds, rounds + 1), repeat=3):
                if sum(map(abs, exponents)) <= rounds:
                    for borrowed in (0, 1):
                        self.check_case(circuit, exponents, rounds, j, borrowed)

    def test_longer_counter_and_boundaries(self):
        rounds = 9
        for j in range(rounds):
            circuit = _build_selection(parameters(2, rounds), j)
            for exponents in ((0, 0), (0, -9), (9, 0), (4, -5), (-8, 1)):
                for borrowed in (0, 1):
                    self.check_case(circuit, exponents, rounds, j, borrowed)

    def test_superposed_signs_indices_enable_and_borrowed_bit(self):
        rounds, j = 5, 2
        circuit = _build_selection(parameters(3, rounds), j)
        cases = (((3, 0, 0), 0), ((0, -3, 0), 1),
                 ((0, 1, 3), 0), ((1, 0, 0), 1))
        amplitudes = (0.5, -0.5, 0.5j, -0.5j)
        source = {registers(e, rounds, b): a for (e, b), a in zip(cases, amplitudes)}
        target = {registers(e, rounds, b, expected(e, j)): a
                  for (e, b), a in zip(cases, amplitudes)}
        result = QuantumSimulator(circuit).simulate_state(source)
        self.assertEqual(result, target)
        self.assertEqual(QuantumSimulator(circuit.inverse()).simulate_state(result), source)

    def test_single_degree_and_invalid_iteration(self):
        circuit = _build_selection(parameters(1, 1), 0)
        for e in (-1, 0, 1):
            self.check_case(circuit, (e,), 1, 0, 1)
        for j in (-1, 3):
            with self.assertRaises(ValueError):
                _build_selection(parameters(3, 3), j)


if __name__ == "__main__":
    unittest.main()
