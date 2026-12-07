"""Check physical lifetimes and scalar-chain semantics, not quantum arithmetic."""

from collections import Counter
from math import prod
import unittest

from secsidh.pebbling import cofactor_schedule, inverse_schedule, ladder_paths


class PebblingTests(unittest.TestCase):
    def execute(self, steps, factors, bits, budget, live):
        """Store integer multiples of P; absence, not scalar zero, means clean."""
        for step in steps:
            wires = (step.base, *step.inputs, *step.outputs)
            self.assertEqual(len(set(wires)), len(wires))
            self.assertTrue(all(0 <= slot < budget - 5 for slot in wires))
            base = live[step.base]
            if step.bit is None:
                self.assertEqual(step.inputs, ())
                expected = (0, base)
            else:
                left, right = (live[slot] for slot in step.inputs)
                self.assertEqual(right - left, base)
                bit = (factors[step.factor] >> (bits - 1 - step.bit)) & 1
                expected = (left + right, 2 * right) if bit else (2 * left, left + right)
                if len(step.outputs) == 1:
                    self.assertEqual(step.bit, bits - 1)
                    expected = expected[:1]
                else:
                    self.assertLess(step.bit, bits - 1)
            self.assertEqual(len(step.outputs), len(expected))
            for slot, value in zip(step.outputs, expected):
                if step.erase:
                    self.assertEqual(live.pop(slot), value)
                else:
                    self.assertNotIn(slot, live)
                    live[slot] = value
            self.assertLessEqual(len(live), budget - 5)
        return live

    def round_trip(self, factors, bits, budget):
        steps = cofactor_schedule(len(factors), bits, budget)
        live = self.execute(steps, factors, bits, budget, {0: 1})
        self.assertEqual(live, {0: 1, 1: prod(factors)})
        self.execute(inverse_schedule(steps), factors, bits, budget, live)
        self.assertEqual(live, {0: 1})
        self.assertEqual(inverse_schedule(inverse_schedule(steps)), steps)

    def test_single_bit_and_terminal_root(self):
        self.round_trip((1,), 1, 9)
        with self.assertRaises(ValueError):
            cofactor_schedule(1, 1, 8)

    def test_small_factor_chains(self):
        for bits in range(2, 6):
            for length in range(1, 6):
                with self.subTest(bits=bits, factors=length):
                    self.round_trip(tuple((1, 2**bits - 1, 2**(bits - 1))[j % 3]
                                          for j in range(length)), bits, 18)

    def test_different_prepare_and_cleanup_capacities(self):
        before, after = ladder_paths(15, 5, 4)
        self.assertEqual((len(before), len(after)), (28, 32))
        for path, capacity in ((before, 5), (after, 4)):
            live = set()
            for bit in path:
                if bit:
                    self.assertIn(bit, live)
                self.assertLessEqual(len(live | {bit + 1}) + (bit == 0), capacity)
                live.symmetric_difference_update({bit + 1})
            self.assertEqual(live, {7, 11, 13, 14})

    def test_standard_route_and_all_cofactors(self):
        degrees = tuple(x for x in range(3, 374, 2)
                        if all(x % q for q in range(2, int(x**0.5) + 1))) + (587,)
        self.assertEqual(len(degrees), 74)
        p = 4 * prod(degrees) - 1
        steps = cofactor_schedule(35, 15, 22)
        counts = Counter('root' if s.bit is None else len(s.outputs) for s in steps)
        self.assertEqual(counts, {'root': 1324, 2: 7054, 1: 139})
        self.assertEqual(max(q for s in steps for q in (s.base, *s.inputs, *s.outputs)), 16)
        # Q's physical slot is borrowed and cleared before the final result is placed.
        self.assertTrue(any(1 in s.outputs and len(s.outputs) == 2 for s in steps))
        for degree in degrees:
            row = []
            for factor in sorted([2, 2, *(q for q in degrees if q != degree)], reverse=True):
                for index, value in enumerate(row):
                    if value * factor < 2**15:
                        row[index] *= factor
                        break
                else:
                    row.append(factor)
            self.assertLessEqual(len(row), 35)
            row += [1] * (35 - len(row))
            self.assertEqual(prod(row) * degree, p + 1)
            live = self.execute(steps, row, 15, 22, {0: 1})
            self.assertEqual(live, {0: 1, 1: (p + 1) // degree})
            self.execute(inverse_schedule(steps), row, 15, 22, live)
            self.assertEqual(live, {0: 1})

    def test_invalid_or_infeasible_parameters(self):
        for args in ((0, 15, 22), (35, 0, 22), (35, 15, 6), (35, 15, 10)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cofactor_schedule(*args)


if __name__ == '__main__':
    unittest.main()
