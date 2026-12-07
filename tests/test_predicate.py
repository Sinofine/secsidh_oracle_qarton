"""Native coherent good-point predicate and its public power schedule."""
from dataclasses import replace
from math import sqrt
import random
import unittest
from qarton.circuit import BitVector, QuantumSimulator
from secsidh.parameters import Parameters
from secsidh.predicate import _build_good_check, workspace_bits
from secsidh.pebbling import power_schedule


class PredicateTests(unittest.TestCase):
    def test_power_schedule_lifetimes_and_values(self):
        for length, checkpoints in ((1,0),(5,3),(9,4),(512,15)):
            steps = power_schedule(length,checkpoints)
            if length == 512:
                self.assertEqual(len(steps),3553)
                self.assertEqual(sum(s is None for _,s,_,_ in steps),4)
            for base in (0,7):
                exponent = (1 << (length-1)) | 1
                live = {}
                for bit,source,target,erase in steps:
                    if source is None:
                        self.assertEqual(bit,0)
                        value = 1
                    else:
                        self.assertIn(source,live)
                        value = live[source][1]
                        self.assertEqual(live[source][0],bit)
                    value = value*value*pow(base,(exponent >> (length-1-bit))&1,101)%101
                    if erase:
                        self.assertEqual(live.pop(target),(bit+1,value))
                    else:
                        self.assertNotIn(target,live)
                        live[target] = bit+1,value
                    self.assertTrue(all(0 <= slot <= checkpoints for slot in live))
                self.assertEqual(live,{0:(length,pow(base,exponent,101))})
        with self.assertRaises(ValueError):
            power_schedule(5,0)

    def test_coherent_failure_xor_and_cleanup(self):
        params = Parameters(11,(3,),1,5,((2,2),),2,12,3,0)
        c = _build_good_check(params)
        rows = []
        for direction in (0,1):
            # Choose a representative for zero, residue and nonresidue.
            a = 5 if direction == 0 else -5 % 11
            for symbol in (0,1,10):
                x = next(x for x in range(11) if pow((x**3+a*x*x+x)%11,5,11)==symbol)
                for q in (3,11):
                    for enabled in (0,1):
                        for failure in (0,1):
                            rows.append((x,q,direction,enabled,failure,symbol))
        source, expected = {}, {}
        for j,(x,q,d,e,f,symbol) in enumerate(rows):
            values = [(5,5),(x,5),(q,5),(d,1),(e,1),(f,1),(0,workspace_bits(params)),(0,5)]
            state = tuple(BitVector.from_int(v,w) for v,w in values)
            out = (*state[:5],BitVector(f ^ (e and not (symbol==1 and q!=11))),state[6])
            source[state] = 1j**j/sqrt(len(rows))
            expected[out] = source[state]
        random.seed(210)
        actual = QuantumSimulator(c).simulate_state(source)
        quantum = {s[:-1]:amp for s,amp in actual.items()}
        self.assertEqual(len(quantum),len(actual))
        self.assertEqual(quantum.keys(),expected.keys())
        for state in expected:
            self.assertLess(abs(quantum[state]-expected[state]),1e-10)
        # The same predicate must erase its result, even with arbitrary flag input.
        random.seed(211)
        again = QuantumSimulator(c).simulate_state(
            {(*s,BitVector.from_int(31,5)):amp for s,amp in expected.items()})
        quantum = {s[:-1]:amp for s,amp in again.items()}
        self.assertEqual(quantum.keys(),{s[:-1] for s in source})
        for state,amp in source.items():
            self.assertLess(abs(quantum[state[:-1]]-amp),1e-10)

    def test_invalid_layout(self):
        params = Parameters(11,(3,),1,5,((2,2),),2,12,3,0)
        for bad in (replace(params,p=12),replace(params,word_bits=3),replace(params,legendre_checkpoints=-1)):
            with self.assertRaises(ValueError):
                workspace_bits(bad)


if __name__ == '__main__':
    unittest.main()
