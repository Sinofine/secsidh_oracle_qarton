"""Shared allocation checked through actual top-level construction and execution."""
from dataclasses import replace
from math import sqrt
import random
import unittest

from qarton.circuit import BitVector, QuantumSimulator
from secsidh.action import build_action
from secsidh.parameters import Parameters
from secsidh.workspace import _workspace_sizes
from secsidh.preparation import workspace_bits as preparation_bits
from secsidh.cofactor import workspace_bits as cofactor_bits
from secsidh.predicate import workspace_bits as predicate_bits
from secsidh.image import workspace_bits as image_bits
from test_ladder import add


PARAMS = Parameters(11,(3,),1,5,((4,),),3,12,3,3)


def classical_image(a, direction, p=11, ell=3):
    signed = a if direction == 0 else -a % p
    for x in range(1,p):
        rhs=(x**3+signed*x*x+x)%p
        if pow(rhs,(p-1)//2,p) != 1:
            continue
        y=next(y for y in range(p) if y*y%p == rhs)
        q=None
        for _ in range((p+1)//ell):
            q=add(q,(x,y),signed,p)
        if q is not None:
            break
    else:
        raise AssertionError('No kernel found')
    uy,ut=(q[0]-1)%p,(q[0]+1)%p  # ell=3: a single kernel factor.
    u=pow(ut,8,p)*pow(signed+2,ell,p)%p
    v=pow(uy,8,p)*pow(signed-2,ell,p)%p
    b=2*(u+v)*pow((u-v)%p,-1,p)%p
    return b if direction == 0 else -b%p


class WorkspaceTests(unittest.TestCase):
    def test_all_stage_ranges_fit_and_peak_changes(self):
        # Exercise peaks owned by image, cofactor, predicate and selection.
        for par,owner in ((PARAMS,'image'),(replace(PARAMS,cofactor_words=24),'cofactor'),
                          (replace(PARAMS,legendre_checkpoints=40),'predicate'),
                          (replace(PARAMS,rounds=1 << 200),'selection')):
            with self.subTest(owner=owner):
                n=par.word_bits
                scratch,feedback=_workspace_sizes(par)
                ends={'selection':par.rounds.bit_length()+3,
                      'preparation':n+preparation_bits(par),
                      'cofactor':2*n+cofactor_bits(par),
                      'predicate':2*n+1+predicate_bits(par),
                      'image':2*n+image_bits(par)}
                self.assertTrue(all(end<=scratch for end in ends.values()))
                self.assertEqual(scratch,ends[owner])
                self.assertEqual(feedback,n)

    def test_construct_full_action_with_different_peaks(self):
        for par in (PARAMS,replace(PARAMS,cofactor_words=24,rounds=2)):
            with self.subTest(rounds=par.rounds):
                c=build_action(par)
                scratch,feedback=_workspace_sizes(par)
                n=par.word_bits
                exponent_bits=len(par.degrees)*(par.rounds.bit_length()+1)
                degree_bits=max(1,(len(par.degrees)-1).bit_length())
                self.assertEqual(c.nbr_qubits(),exponent_bits+2*n+degree_bits+2+scratch)
                self.assertEqual(c.nbr_cbits(),feedback+2*par.rounds*(n+1))

    def test_one_round_reuses_workspace_and_clears_checks(self):
        par=PARAMS
        c=build_action(par)
        scratch,feedback=_workspace_sizes(par)
        work=par.word_bits+3+scratch
        source={}; expected={}
        for j,e in enumerate((0,1,-1)):
            encoded=abs(e)|((e<0)<<1)
            src=tuple(BitVector.from_int(v,w) for v,w in
                      ((encoded,2),(5,5),(0,work),(0,feedback),(0,12)))
            amplitude=1j**j/sqrt(3)
            source[src]=amplitude
            a=5 if e==0 else classical_image(5,int(e<0))
            expected[(src[0],BitVector.from_int(a,5),src[2],src[4])]=amplitude
        random.seed(421)
        actual=QuantumSimulator(c).simulate_state(source)
        # Feedback is disposable; every acceptance record and work bit must be zero.
        quantum={(s[0],s[1],s[2],s[4]):amp for s,amp in actual.items()}
        self.assertEqual(len(quantum),len(actual))
        error=sum(abs(quantum.get(s,0)-expected.get(s,0))**2
                  for s in quantum.keys()|expected.keys())
        self.assertLess(error,1e-18)


if __name__=='__main__':
    unittest.main()
