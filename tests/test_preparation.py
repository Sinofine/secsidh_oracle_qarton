"""Composed native preparation against independently enumerated good points."""
from cmath import exp
from math import acos, sqrt
import random
import unittest

from qarton.circuit import BitVector, QuantumSimulator
from secsidh.parameters import Parameters
from secsidh.preparation import _build_sample_preparation, _build_good_phase, workspace_bits
from secsidh.cofactor import workspace_bits as cofactor_bits
from secsidh.predicate import workspace_bits as predicate_bits
from test_ladder import add


def good_points(p,a,ell):
    good = []
    for x in range(1,p):
        f = (x**3+a*x*x+x)%p
        if pow(f,(p-1)//2,p) != 1:
            continue
        y = next(y for y in range(p) if y*y%p==f)
        Q = None
        for _ in range((p+1)//ell):
            Q = add(Q,(x,y),a,p)
        if Q is not None:
            good.append(x)
    return good


def state(params,A,P,degree,direction,enable):
    n = params.word_bits
    values = ((A,n),(P,n),(degree,max(1,(len(params.degrees)-1).bit_length())),
              (direction,1),(enable,1),(0,workspace_bits(params)),(0,n))
    return tuple(BitVector.from_int(v,w) for v,w in values)


def check(test,circuit,source,expected):
    actual = QuantumSimulator(circuit).simulate_state(source)
    quantum = {s[:-1]:amp for s,amp in actual.items()}
    test.assertEqual(len(quantum),len(actual))
    # Cancellation can leave tiny amplitudes on bad points; bound their norm.
    error = sum(abs(quantum.get(s,0)-expected.get(s,0))**2
                for s in quantum.keys() | expected.keys())
    test.assertLess(error,1e-18)


class PreparationTests(unittest.TestCase):
    def test_good_support_uniformity_direction_enable_and_inverse(self):
        params = Parameters(11,(3,),1,5,((4,),),3,12,3,0)
        n,p = params.word_bits,params.p
        source,expected = {},{}
        angle = acos(1-1/(2*((p+1)*2/(6*(p-1)))))
        for j,(direction,enabled,x) in enumerate(((0,1,0),(1,1,0),(1,0,7))):
            src = state(params,5,x,0,direction,enabled)
            amplitude = 1j**j/sqrt(3)
            source[src] = amplitude
            if enabled:
                good = good_points(p,5 if not direction else -5%p,3)
                self.assertEqual(len(good),4)
                for x in good:
                    expected[state(params,5,x,0,direction,enabled)[:-1]] = amplitude*(exp(1j*angle)-1)/sqrt(p-1)
            else:
                expected[src[:-1]] = amplitude
        self.assertEqual(workspace_bits(params),n+max(cofactor_bits(params),1+predicate_bits(params)))
        random.seed(301)
        check(self,_build_sample_preparation(params),source,expected)
        random.seed(302)
        # Independent ideal prepared state tests the explicit inverse as well.
        inverse_input = {(*s,BitVector.from_int(0,n)):amp for s,amp in expected.items()}
        check(self,_build_sample_preparation(params,inverse=True),inverse_input,
              {s[:-1]:amp for s,amp in source.items()})

    def test_degree_superposition_in_complete_good_phase(self):
        params = Parameters(59,(3,5),1,6,((20,),(12,)),5,14,3,0)
        source,expected = {},{}
        for degree,ell in enumerate(params.degrees):
            good = good_points(59,0,ell)
            bad = next(x for x in range(1,59) if x not in good)
            angle = acos(1-1/(2*((60*(ell-1))/(2*ell*58))))
            for j,x in enumerate((good[0],bad)):
                src = state(params,0,x,degree,degree,1)
                amplitude = 1j**(2*degree+j)/2
                source[src] = amplitude
                expected[src[:-1]] = amplitude*(exp(1j*angle) if j==0 else 1)
        random.seed(303)
        check(self,_build_good_phase(params),source,expected)


if __name__ == '__main__':
    unittest.main()
