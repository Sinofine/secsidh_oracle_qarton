"""Check selected phases as complex amplitudes, including unused indices."""

from math import sqrt
import unittest

from qarton.circuit import BitVector, Circuit, QuantumSimulator

from secsidh.parameters import Parameters
from secsidh.preparation import _build_interval_state, _build_selected_phase, _build_zero_phase


def parameters(degrees=(3, 5, 7), p=419):
    return Parameters(p, degrees, 1, p.bit_length(), (), 1, 0, 0, 0)


def state(index, flag, borrowed, width=2):
    return (BitVector.from_int(index, width), BitVector(flag), BitVector(0, borrowed))


def multiplier(p, ell):
    # Independent expression for exp(i theta), avoiding the builder's acos.
    real = 1 - ell * (p - 1) / ((p + 1) * (ell - 1))
    return complex(real, sqrt(1 - real * real))


def zero_state(x, index, enable, borrowed, n=4, degree_bits=1):
    return (BitVector.from_int(x, n), BitVector.from_int(index, degree_bits),
            BitVector(enable), BitVector(0, 0, borrowed))


class SelectedPhaseTests(unittest.TestCase):
    def assert_state_close(self, actual, expected):
        for key in actual.keys() | expected.keys():
            self.assertLess(abs(actual.get(key, 0) - expected.get(key, 0)), 1e-12)

    def test_all_indices_flags_borrowed_values_and_inverse(self):
        params = parameters()
        for inverse in (False, True):
            circuit = _build_selected_phase(params, inverse=inverse)
            self.assertEqual(circuit.nbr_qubits(), 5)
            self.assertEqual(circuit.nbr_cbits(), 0)
            for i in range(4):
                for flag in (0, 1):
                    for borrowed in (0, 1):
                        source = state(i, flag, borrowed)
                        phase = multiplier(params.p, params.degrees[i]) if flag and i < 3 else 1
                        if inverse:
                            phase = complex(phase).conjugate()
                        self.assert_state_close(circuit.simulate_state(source), {source: phase})

    def test_relative_phases_in_superposition_and_round_trip(self):
        params = parameters()
        forward = _build_selected_phase(params)
        backward = _build_selected_phase(params, inverse=True)
        source = {state(i, f, b): (1j ** (i + f + b)) / 4
                  for i in range(4) for f in (0, 1) for b in (0, 1)}
        expected = {s: a * (multiplier(params.p, params.degrees[s[0].to_int()])
                           if s[1].to_int() and s[0].to_int() < 3 else 1)
                    for s, a in source.items()}
        self.assert_state_close(QuantumSimulator(forward).simulate_state(source), expected)
        combined = Circuit()
        registers = [combined.add_input_output(n) for n in (2, 1, 2)]
        combined.append(forward, *registers)
        combined.append(backward, *registers)
        combined.freeze()
        self.assert_state_close(QuantumSimulator(combined).simulate_state(source), source)

    def test_single_degree_and_invalid_parameters(self):
        circuit = _build_selected_phase(parameters((3,), 11))
        source = state(0, 1, 1, width=1)
        self.assert_state_close(circuit.simulate_state(source), {source: multiplier(11, 3)})
        for params in (parameters((), 11), parameters((2,), 11),
                       parameters((5,), 11), parameters((3,), 2)):
            with self.assertRaises(ValueError):
                _build_selected_phase(params)

    def test_zero_phase_on_all_small_basis_inputs(self):
        params = parameters((3,), 11)
        circuit = _build_zero_phase(params)
        self.assertEqual(circuit.nbr_qubits(), 9)
        self.assertEqual(circuit.nbr_cbits(), 0)
        for x in range(16):
            for index in (0, 1):  # index 1 is unused and must remain identity
                for enable in (0, 1):
                    for borrowed in (0, 1):
                        source = zero_state(x, index, enable, borrowed)
                        phase = multiplier(11, 3) if x == 0 and enable and index == 0 else 1
                        self.assert_state_close(circuit.simulate_state(source), {source: phase})

    def test_zero_phase_coherent_controls_and_inverse(self):
        params = parameters()
        forward = _build_zero_phase(params)
        backward = _build_zero_phase(params, inverse=True)
        cases = ((0, 0, 1, 0), (0, 1, 1, 1), (0, 2, 1, 0), (0, 3, 1, 1),
                 (0, 0, 0, 1), (37, 1, 1, 0), (1, 2, 0, 1), (511, 0, 1, 1))
        source, expected, inverse_expected = {}, {}, {}
        for k, (x, index, enable, borrowed) in enumerate(cases):
            s = zero_state(x, index, enable, borrowed, n=9, degree_bits=2)
            amplitude = (1j ** k) / sqrt(8)
            phase = (multiplier(params.p, params.degrees[index])
                     if x == 0 and enable and index < 3 else 1)
            source[s] = amplitude
            expected[s] = amplitude * phase
            inverse_expected[s] = amplitude * complex(phase).conjugate()
        self.assert_state_close(QuantumSimulator(forward).simulate_state(source), expected)
        self.assert_state_close(QuantumSimulator(backward).simulate_state(source), inverse_expected)
        combined = Circuit()
        registers = [combined.add_input_output(n) for n in (9, 2, 1, 3)]
        combined.append(forward, *registers)
        combined.append(backward, *registers)
        combined.freeze()
        self.assert_state_close(QuantumSimulator(combined).simulate_state(source), source)

    def test_interval_and_zero_phase_compose_with_shared_workspace(self):
        params = parameters((3,), 11)
        circuit = Circuit()
        P, degree, enable, work = [circuit.add_input_output(n) for n in (4, 1, 1, 3)]
        circuit.append(_build_interval_state(params, inverse=True), P, enable, work[:2])
        circuit.append(_build_zero_phase(params), P, degree, enable, work)
        circuit.append(_build_interval_state(params), P, enable, work[:2])
        circuit.freeze()
        self.assertEqual(circuit.nbr_qubits(), 9)
        # D = I + (z-1)|uniform><uniform|, acting on |1>.
        z = multiplier(11, 3)
        expected = {zero_state(x, 0, 1, 1): (z - 1) / 10 + (x == 1)
                    for x in range(1, 11)}
        self.assert_state_close(circuit.simulate_state(zero_state(1, 0, 1, 1)), expected)

    def test_zero_phase_invalid_word_width(self):
        with self.assertRaises(ValueError):
            _build_zero_phase(Parameters(11, (3,), 1, 3, (), 1, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
