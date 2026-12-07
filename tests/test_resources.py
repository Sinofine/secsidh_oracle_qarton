"""Composed resource accounting must match a fully constructed action."""
from dataclasses import replace
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from secsidh.action import build_action
from secsidh.resources import count, summarize
from test_workspace import PARAMS


class ResourceTests(unittest.TestCase):
    def test_composition_matches_full_action(self):
        self.check_composition(PARAMS)

    def test_shared_composition_matches_full_action(self):
        self.check_composition(replace(PARAMS, word_bits=6, cofactor_words=16))

    def check_composition(self, parameters):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            report = summarize(parameters, Path(directory) / 'resources.json')
        actual = count(build_action(parameters))
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['action']['gates'], actual['gates'])
        self.assertEqual(report['action']['classically_conditional'], actual['classically_conditional'])
        self.assertEqual(report['space']['total_qubits'], actual['qubits'])
        self.assertEqual(report['space']['total_cbits'], actual['cbits'])

    def test_streamed_eea_matches_executable_variants(self):
        from secsidh.luo import primitive
        from secsidh.luo_resources import eea_counts
        for p in (11, 19):
            for inverse in (False, True):
                for controlled in (False, True):
                    with self.subTest(p=p, inverse=inverse, controlled=controlled):
                        actual = count(primitive('eea', 5, p, inverse=inverse, controlled=controlled))
                        streamed = eea_counts(p, inverse, controlled)
                        for key in ('gates', 'classically_conditional', 'qubits', 'cbits'):
                            self.assertEqual(streamed[key], actual[key])

    def test_analysis_scope_does_not_poison_executable_cache(self):
        from secsidh.luo import primitive
        from secsidh.luo_resources import EEAResourceCall, resource_calls
        normal = primitive('eea', 5, 11)
        with resource_calls():
            call = primitive('eea', 5, 11)
            self.assertIsInstance(call, EEAResourceCall)
            with self.assertRaises(TypeError):
                list(call.iterate_operations())
            with self.assertRaises(TypeError):
                call.depth()
        self.assertIs(primitive('eea', 5, 11), normal)

    def test_counting_builder_is_fresh_and_not_executable(self):
        from secsidh.luo_resources import ResourceCircuit
        circuit = ResourceCircuit()
        other = ResourceCircuit()
        self.assertIsNot(circuit, other)
        wires = circuit.add_input_output(3)
        circuit.ccx(*wires)
        circuit.freeze()
        self.assertEqual(count(circuit)['gates'], {'ccx': 1})
        with self.assertRaises(TypeError):
            list(circuit.iterate_operations())
        with self.assertRaises(TypeError):
            circuit.depth()

    def test_streamed_image_includes_kernel_advances(self):
        from secsidh.image import _build_image
        from secsidh.luo_resources import ResourceCircuit, resource_calls
        from test_image import params
        parameters = params(19, (3, 7))
        for inverse in (False, True):
            actual = count(_build_image(parameters, inverse=inverse))
            with resource_calls():
                streamed = count(_build_image(parameters, inverse=inverse,
                                              circuit_factory=ResourceCircuit))
            for key in ('gates', 'classically_conditional', 'qubits', 'cbits'):
                self.assertEqual(streamed[key], actual[key])
