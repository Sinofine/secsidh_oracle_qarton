"""Native image gates versus affine kernel points and the coefficient formula."""
from math import sqrt
import random
import unittest
from qarton.circuit import BitVector, QuantumSimulator, Circuit
from secsidh.parameters import Parameters
from secsidh.image import _build_image, _build_curve_coefficient, _build_kernel_products, _local_bits, workspace_bits
from tests.test_ladder import add


def kernel(p,ell):
    for a in (*range(1,p),0):
        if (a*a-4)%p == 0:
            continue
        for x in range(2,p-1):
            for y in range(1,p):
                if y*y%p != (x*x*x+a*x*x+x)%p:
                    continue
                point=(x,y)
                q=None
                xs=[]
                for j in range(1,ell+1):
                    q=add(q,point,a,p)
                    if q is None:
                        break
                    if j <= (ell-1)//2:
                        xs.append(q[0])
                if j == ell and q is None:
                    uy=ut=1
                    for z in xs:
                        uy=uy*(z-1)%p; ut=ut*(z+1)%p
                    return a,x,uy,ut
    raise AssertionError('No kernel found')


def params(p,degrees):
    return Parameters(p,degrees,1,max(5,p.bit_length()),tuple(((p+1)//ell,) for ell in degrees),4,16,0,3)


class ImageTests(unittest.TestCase):
    def check(self,c,source,expected):
        random.seed(73)
        result=QuantumSimulator(c).simulate_state(source)
        quantum={s[:-1]:amp for s,amp in result.items()}
        error=sum(abs(quantum.get(s,0)-expected.get(s,0))**2 for s in quantum.keys()|expected.keys())
        self.assertLess(error,1e-18)

    def test_full_image_and_explicit_erasure(self):
        par=params(11,(3,))
        n,p=par.word_bits,par.p
        a,q,uy,ut=kernel(p,3)
        aa=pow(ut,8,p)*pow(a+2,3,p)%p
        dd=pow(uy,8,p)*pow(a-2,3,p)%p
        b=2*(aa+dd)*pow((aa-dd)%p,-1,p)%p
        source={}; expected={}
        for direction,enable in ((0,1),(1,1),(0,0),(1,0)):
            A=a if not direction else -a%p
            initial=0 if enable else 7
            values=((A,n),(q,n),(initial,n),(0,1),(direction,1),(enable,1),(0,workspace_bits(par)),(0,n))
            src=tuple(BitVector.from_int(v,k) for v,k in values)
            out=(*src[:2],BitVector.from_int((b if not direction else -b%p) if enable else initial,n),*src[3:-1])
            amp=1j**(2*direction+enable)/2
            source[src]=amp; expected[out]=amp
        self.check(_build_image(par),source,expected)
        self.check(_build_image(par,inverse=True),{(*s,BitVector.from_int(0,n)):amp for s,amp in expected.items()},
                   {s[:-1]:amp for s,amp in source.items()})

    def test_selected_coefficient_and_zero_denominator(self):
        # Image only needs an actual kernel; these curves need not have p+1 points.
        par=params(19,(3,7))
        n,p=par.word_bits,par.p
        source={}; expected={}
        for degree,ell in enumerate(par.degrees):
            a,q,uy,ut=kernel(p,ell)
            aa=pow(ut,8,p)*pow(a+2,ell,p)%p
            dd=pow(uy,8,p)*pow(a-2,ell,p)%p
            b=2*(aa+dd)*pow((aa-dd)%p,-1,p)%p
            direction=degree
            A=a if not direction else -a%p
            values=((A,n),(uy,n),(ut,n),(0,n),(degree,1),(direction,1),(1,1),(0,_local_bits(par,True)),(0,n))
            src=tuple(BitVector.from_int(v,k) for v,k in values)
            out=(*src[:3],BitVector.from_int(b if not direction else -b%p,n),*src[4:-1])
            source[src]=1j**degree/sqrt(3); expected[out]=source[src]
        # UY=UT=0 gives numerator=denominator=0: the defined output is zero.
        src=tuple(BitVector.from_int(v,k) for v,k in
                  ((0,n),(0,n),(0,n),(0,n),(0,1),(0,1),(1,1),(0,_local_bits(par,True)),(0,n)))
        source[src]=-1/sqrt(3); expected[src[:-1]]=source[src]
        self.check(_build_curve_coefficient(par),source,expected)
        self.check(_build_curve_coefficient(par,inverse=True),
                   {(*s,BitVector.from_int(0,n)):amp for s,amp in expected.items()},
                   {s[:-1]:amp for s,amp in source.items()})

    def test_invalid_kernel_extension_cleans(self):
        par=params(19,(7,))
        n=par.word_bits
        c=Circuit()
        widths=(n,n,n,n,1,1,_local_bits(par),n)
        ports=[c.add_input_output(width,classical=i==7) for i,width in enumerate(widths)]
        c.append(_build_kernel_products(par),*ports)
        c.append(_build_kernel_products(par,inverse=True),*ports)
        c.freeze()
        source={}
        for j,q in enumerate((0,1,par.p)):
            src=tuple(BitVector.from_int(value,width) for value,width in
                      zip((0,q,0,0,0,0,0,0),widths))
            source[src]=1j**j/sqrt(3)
        self.check(c,source,{s[:-1]:amp for s,amp in source.items()})

    def test_kernel_walk_and_degree_selection(self):
        # Image only needs an actual kernel; these curves need not have p+1 points.
        par=params(19,(3,7))
        n,p=par.word_bits,par.p
        source={}; expected={}
        # Degree seven exercises forward and backward pair advancement.
        rows=[(i,*kernel(p,ell)) for i,ell in enumerate(par.degrees)]
        for index,(degree,a,q,uy,ut) in enumerate(rows):
            values=((a,n),(q,n),(0,n),(0,n),(degree,1),(0,1),(0,_local_bits(par)),(0,n))
            src=tuple(BitVector.from_int(v,k) for v,k in values)
            amp=1j**index/sqrt(2)
            source[src]=amp
            expected[(*src[:2],BitVector.from_int(uy,n),BitVector.from_int(ut,n),*src[4:-1])]=amp
        self.check(_build_kernel_products(par),source,expected)
        self.check(_build_kernel_products(par,inverse=True),{(*s,BitVector.from_int(0,n)):amp for s,amp in expected.items()},
                   {s[:-1]:amp for s,amp in source.items()})


if __name__=='__main__':
    unittest.main()
