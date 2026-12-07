"""Zero-target isogeny image: kernel products, coefficient, product erasure."""
from qarton.circuit import Circuit, qc_reg_from_bits
from .gates import _mcx
from .luo import primitive, history_bits
from .pebbling import power_schedule


_FLAGS = 14  # six arithmetic helpers and eight explicit Boolean/borrowed bits


def _word_count(parameters, coefficient=False):
    if parameters.word_bits < 5 or parameters.p % 2 == 0 or not 2 < parameters.p < 1 << parameters.word_bits:
        raise ValueError('Image needs n >= 5 and room for compact infinity')
    if not parameters.degrees or any(ell < 3 or ell % 2 == 0 for ell in parameters.degrees):
        raise ValueError('Image degrees must be odd and at least three')
    if parameters.image_checkpoints < 0:
        raise ValueError('Nonnegative power checkpoint count required')
    return 6 + max(2, parameters.image_checkpoints) if coefficient else 8


def _local_bits(parameters, coefficient=False):
    return _word_count(parameters, coefficient)*parameters.word_bits + history_bits(parameters.p) + _FLAGS


def workspace_bits(parameters):
    return 2*parameters.word_bits + max(_local_bits(parameters), _local_bits(parameters, True))


class _Arithmetic:
    """Explicit Luo wiring shared by the two image components, not a backend API."""
    def __init__(self, circuit, parameters, work, feedback, dirty):
        self.c, self.n, self.p = circuit, parameters.word_bits, parameters.p
        self.feedback, self.dirty = feedback, dirty
        self.history = work[-_FLAGS-history_bits(self.p):-_FLAGS]
        self.aux = work[-_FLAGS:-8]
        (self.ctrl, self.borrowed, self.zero, self.factor_zero, self.selected,
         self.combined, self.c_zero, self.qinf) = work[-8:]
        self.E = None  # Assigned an explicit n-bit EEA work word by the caller.

    def eq(self, word, value, out):
        zeros = [q for i,q in enumerate(word) if not (value>>i)&1]
        for q in zeros:
            self.c.x(q)
        _mcx(self.c,tuple(word),out,self.borrowed)
        for q in reversed(zeros):
            self.c.x(q)

    def choose(self, degree, values):
        for value in values:
            self.eq(degree,value,self.selected)

    def copy(self, source, target, control=None):
        for x,y in zip(source,target):
            if control is None:
                self.c.cx(x,y)
            else:
                self.c.ccx(control,x,y)

    def swap(self, left, right, control=None):
        for a,b in zip(left,right):
            self.c.cx(a,b)
            if control is None:
                self.c.cx(b,a)
            else:
                self.c.ccx(control,b,a)
            self.c.cx(a,b)

    def call(self, kind, *regs, inverse=False, value=0, control=None):
        external = kind in ('mul','square') and control is not None
        if kind in ('mul','square'):
            wires = (*regs,self.aux[:5 if kind=='mul' else 6])
        elif kind == 'eea':
            core = self.p.bit_length()
            wires = (regs[0][:core],self.E[:core],self.history)
        elif kind == 'double':
            wires = (*regs,self.dirty,self.aux[:4])
        else:
            if control is None:
                self.c.x(self.ctrl)
            wires = ((self.ctrl if control is None else control,),*regs,
                     *((self.dirty,) if kind in ('const','neg') else ()),
                     self.aux[:5 if kind=='add' else 4])
        child = primitive(kind,self.n,self.p,inverse,value,external)
        self.c.append(child,qc_reg_from_bits(*wires,*((control,) if external else ()),(self.borrowed,)),
                      self.feedback[:child.nbr_cbits()])
        if kind not in ('mul','square','eea','double') and control is None:
            self.c.x(self.ctrl)

    def divide(self, numerator, denominator, target, inverse=False, control=None):
        # Total extension: a zero denominator writes zero; its flag is retained.
        self.eq(denominator,0,self.zero)
        self.call('const',denominator,value=1,control=self.zero)
        self.call('eea',denominator)
        self.c.x(self.zero)
        controls = (self.zero,) if control is None else (control,self.zero)
        _mcx(self.c,controls,self.combined,self.borrowed)
        self.c.x(self.zero)
        self.call('mul',numerator,denominator,target,inverse=inverse,control=self.combined)
        self.c.x(self.zero)
        _mcx(self.c,controls,self.combined,self.borrowed)
        self.c.x(self.zero)
        self.call('eea',denominator,inverse=True)
        self.call('const',denominator,value=1,inverse=True,control=self.zero)
        self.eq(denominator,0,self.zero)

    def multiply_in_place(self, acc, factor, temp, inverse=False, control=None):
        # Replace a zero factor by one to extend multiplication to a permutation.
        self.eq(factor,0,self.factor_zero)
        self.call('const',factor,value=1,control=self.factor_zero)
        if not inverse:
            self.call('mul',acc,factor,temp,control=control)
            self.swap(acc,temp,control)
        self.call('eea',factor)
        self.call('mul',acc,factor,temp,inverse=not inverse,control=control)
        self.call('eea',factor,inverse=True)
        if inverse:
            self.swap(acc,temp,control)
            self.call('mul',acc,factor,temp,inverse=True,control=control)
        self.call('const',factor,value=1,inverse=True,control=self.factor_zero)
        self.eq(factor,0,self.factor_zero)


def _build_kernel_products(parameters, *, inverse=False, circuit_factory=Circuit):
    """Ports (A,Q,UY,UT,degree,direction,workspace,feedback); zero product targets."""
    n,p = parameters.word_bits,parameters.p
    c = circuit_factory()
    A,Q,UY,UT = [c.add_input_output(n) for _ in range(4)]
    degree = c.add_input_output(max(1,(len(parameters.degrees)-1).bit_length()))
    direction = c.add_input_output(1)
    work = c.add_input_output(_local_bits(parameters))
    feedback = c.add_input_output(n,classical=True)
    r0,r1,C,N,D,t,M,E = [work[i*n:(i+1)*n] for i in range(8)]
    ar = _Arithmetic(c,parameters,work,feedback,A)
    ar.E = E

    def formulas(ops, erase=False):
        for kind,regs,undo,value in (reversed(ops) if erase else ops):
            ar.call(kind,*regs,inverse=undo ^ erase,value=value)

    def double(erase=False):
        ops = [('square',(Q,t),False,0)]
        for x in (A,Q):
            ops += [('mul',(x,t,N),False,0),('add',(N,D),False,0),('mul',(x,t,N),True,0)]
        ops += [('add',(Q,D),False,0),('double',(D,),False,0),('double',(D,),False,0),
                ('const',(t,),True,1),('square',(t,N),False,0),('const',(t,),False,1),
                ('square',(Q,t),True,0)]
        formulas(ops)
        ar.divide(N,D,r1,erase)
        formulas(ops,True)

    def delta(erase=False):
        ops = [('mul',(r1,Q,t),False,0),('const',(t,),True,1),('square',(t,N),False,0),
               ('const',(t,),False,1),('mul',(r1,Q,t),True,0),
               ('add',(r1,t),False,0),('add',(Q,t),True,0),('square',(t,D),False,0),
               ('add',(Q,t),False,0),('add',(r1,t),True,0)]
        formulas(ops)
        ar.divide(N,D,C,erase)
        formulas(ops,True)

    def advance(back=False):
        if back:
            ar.swap(r0,r1)
        delta()
        # C/x with 0->0 is an involution if C!=0. Use C=1 on invalid branches.
        ar.eq(C,0,ar.c_zero)
        ar.call('const',C,value=1,control=ar.c_zero)
        ar.divide(C,r0,M)
        ar.swap(r0,M)
        ar.divide(C,r0,M,True)
        ar.call('const',C,value=1,inverse=True,control=ar.c_zero)
        ar.eq(C,0,ar.c_zero)
        delta(True)
        if not back:
            ar.swap(r0,r1)

    maximum = (max(parameters.degrees)-1)//2
    def accumulate(j, erase=False):
        choices = tuple(i for i,ell in enumerate(parameters.degrees) if (ell-1)//2 >= j)
        ar.choose(degree,choices)
        point = r0 if j==1 else r1
        for acc,offset in ((UY,-1),(UT,1)):
            ar.copy(point,t)
            ar.call('const',t,value=offset)
            ar.multiply_in_place(acc,t,M,erase,ar.selected)
            ar.call('const',t,value=offset,inverse=True)
            ar.copy(point,t)
        ar.choose(degree,choices)

    # A is the dirty word for constants elsewhere; use Q while negating A.
    ar.dirty = Q
    ar.call('neg',A,control=direction[0])
    ar.dirty = A
    ar.eq(Q,p,ar.qinf)
    for i,q in enumerate(Q):
        if (p>>i)&1:
            c.cx(ar.qinf,q)
    if not inverse:
        c.x(UY[0]); c.x(UT[0])
    ar.copy(Q,r0)
    if maximum >= 2:
        double()
    if inverse:
        for j in range(3,maximum+1):
            advance()
        for j in range(maximum,0,-1):
            accumulate(j,True)
            if j>=3:
                advance(True)
    else:
        for j in range(1,maximum+1):
            if j>=3:
                advance()
            accumulate(j)
        for j in range(maximum,2,-1):
            advance(True)
    if maximum >= 2:
        double(True)
    ar.copy(Q,r0)
    if inverse:
        c.x(UY[0]); c.x(UT[0])
    for i,q in enumerate(Q):
        if (p>>i)&1:
            c.cx(ar.qinf,q)
    ar.eq(Q,p,ar.qinf)
    ar.dirty = Q
    ar.call('neg',A,control=direction[0])
    c.freeze()
    return c


def _build_curve_coefficient(parameters, *, inverse=False, circuit_factory=Circuit):
    """Ports (A,UY,UT,B,degree,direction,enable,workspace,feedback)."""
    n = parameters.word_bits
    c = circuit_factory()
    A,UY,UT,B = [c.add_input_output(n) for _ in range(4)]
    degree = c.add_input_output(max(1,(len(parameters.degrees)-1).bit_length()))
    direction,enable = [c.add_input_output(1) for _ in range(2)]
    work = c.add_input_output(_local_bits(parameters,True))
    feedback = c.add_input_output(n,classical=True)
    words = [work[i*n:(i+1)*n] for i in range(_word_count(parameters,True))]
    alpha,beta,t0,t1,t2,M,*pool = words
    ar = _Arithmetic(c,parameters,work,feedback,A)
    # weighted() clears t2 before division; division clears E before reuse.
    # The same lifetime separation holds for explicit erasure.
    ar.E = t2
    bits = max(parameters.degrees).bit_length()
    steps = power_schedule(bits,parameters.image_checkpoints)

    def power(base, output, erase=False):
        slots = [output,*pool[:parameters.image_checkpoints]]
        for bit,source,target,undo in (reversed(steps) if erase else steps):
            undo ^= erase
            choices = tuple(i for i,ell in enumerate(parameters.degrees)
                            if (ell >> (bits-1-bit)) & 1)
            ar.choose(degree,choices)
            dest = slots[target]
            if source is None:
                c.x(ar.selected); c.cx(ar.selected,dest[0]); c.x(ar.selected)
                ar.copy(base,dest,ar.selected)
            else:
                ar.call('square',slots[source],M)
                if undo:
                    ar.call('mul',M,base,dest,inverse=True,control=ar.selected)
                c.x(ar.selected); ar.copy(M,dest,ar.selected); c.x(ar.selected)
                if not undo:
                    ar.call('mul',M,base,dest,control=ar.selected)
                ar.call('square',slots[source],M,inverse=True)
            ar.choose(degree,choices)

    def exponent(offset,output,erase=False):
        ar.copy(A,t0)
        ar.call('const',t0,value=offset)
        power(t0,output,erase)
        ar.call('const',t0,value=offset,inverse=True)
        ar.copy(A,t0)

    # Cleared power checkpoints become the two retained weighted products.
    a,d = pool[:2]
    def weighted(product,exponent,target,erase=False):
        ar.call('square',product,t0)
        ar.call('square',t0,t1)
        ar.call('square',t1,t2)
        ar.call('mul',t2,exponent,target,inverse=erase)
        ar.call('square',t1,t2,inverse=True)
        ar.call('square',t0,t1,inverse=True)
        ar.call('square',product,t0,inverse=True)

    def sign():
        c.ccx(direction[0],enable[0],ar.combined)
        ar.call('neg',B,control=ar.combined)
        c.ccx(direction[0],enable[0],ar.combined)

    ar.dirty = UY
    ar.call('neg',A,control=direction[0])
    ar.dirty = A
    exponent(2,alpha); exponent(-2,beta)
    weighted(UT,alpha,a); weighted(UY,beta,d)
    ar.call('add',a,t0); ar.call('add',d,t0); ar.call('double',t0)
    ar.call('add',a,t1); ar.call('add',d,t1,inverse=True)
    if inverse:
        sign()
    ar.divide(t0,t1,B,inverse,enable[0])
    if not inverse:
        sign()
    ar.call('add',d,t1); ar.call('add',a,t1,inverse=True)
    ar.call('double',t0,inverse=True)
    ar.call('add',d,t0,inverse=True); ar.call('add',a,t0,inverse=True)
    weighted(UY,beta,d,True); weighted(UT,alpha,a,True)
    exponent(-2,beta,True); exponent(2,alpha,True)
    ar.dirty = UY
    ar.call('neg',A,control=direction[0])
    c.freeze()
    return c


def _build_image(parameters, *, inverse=False, circuit_factory=Circuit):
    """Ports (A,Q,B,degree,direction,enable,workspace,feedback).

    A is canonical in F_p; Q is a canonical coordinate or compact infinity p.
    For a valid odd-order kernel Q, write the signed image coefficient into
    zero B, or erase the matching B with inverse=True. Preserve inputs and
    clear workspace. Disabled branches preserve B. Arithmetic supplies explicit
    erasure circuits, including measurement feedback; no XOR-target contract.
    """
    n = parameters.word_bits
    c = circuit_factory()
    A,Q,B = [c.add_input_output(n) for _ in range(3)]
    degree = c.add_input_output(max(1,(len(parameters.degrees)-1).bit_length()))
    direction,enable = [c.add_input_output(1) for _ in range(2)]
    work = c.add_input_output(workspace_bits(parameters))
    feedback = c.add_input_output(n,classical=True)
    UY,UT,local = work[:n],work[n:2*n],work[2*n:]
    c.append(_build_kernel_products(parameters, circuit_factory=circuit_factory),A,Q,UY,UT,degree,direction,
             local[:_local_bits(parameters)],feedback)
    c.append(_build_curve_coefficient(parameters,inverse=inverse, circuit_factory=circuit_factory),A,UY,UT,B,
             degree,direction,enable,local[:_local_bits(parameters,True)],feedback)
    c.append(_build_kernel_products(parameters,inverse=True, circuit_factory=circuit_factory),A,Q,UY,UT,degree,
             direction,local[:_local_bits(parameters)],feedback)
    c.freeze()
    return c
