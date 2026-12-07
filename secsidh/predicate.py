"""Clean good-point predicate, using the signed-curve convention of the summary."""
from qarton.circuit import Circuit, qc_reg_from_bits
from .gates import _mcx
from .luo import primitive
from .pebbling import power_schedule


def workspace_bits(parameters):
    n, p, checkpoints = parameters.word_bits, parameters.p, parameters.legendre_checkpoints
    if n < 1 or not 2 < p < 1 << n or p % 2 == 0 or checkpoints < 0:
        raise ValueError('Odd field modulus, room for infinity and nonnegative checkpoints required')
    # F, Legendre output, square/product temporary, checkpoints, ten helper bits.
    return (checkpoints + 3)*n + 10


def _build_good_check(parameters):
    """Ports (A,P,Q,direction,enable,failure,workspace,feedback).

    For canonical A,P and compact Q, XOR enable AND NOT G into any failure bit.
    G=[(P^3+(-1)^direction*A*P^2+P)^((p-1)/2)=1] AND [Q!=p].
    Preserve inputs and clear workspace; feedback has n reusable classical bits.
    The public modulus is assumed prime. No acceptance measurement is performed.
    """
    n, p = parameters.word_bits, parameters.p
    size = workspace_bits(parameters)
    steps = power_schedule(n, parameters.legendre_checkpoints)
    circuit = Circuit()
    A, P, Q = [circuit.add_input_output(n) for _ in range(3)]
    direction, enable, failure = [circuit.add_input_output(1) for _ in range(3)]
    work = circuit.add_input_output(size)
    feedback = circuit.add_input_output(n, classical=True)
    F, L, temp = work[:n], work[n:2*n], work[2*n:3*n]
    slots = [L, *(work[(3+i)*n:(4+i)*n] for i in range(parameters.legendre_checkpoints))]
    aux = work[-10:-4]
    control, borrowed, legendre, finite = work[-4:]

    def call(kind, *regs, inverse=False, selected=None):
        if kind in ('mul','square'):
            wires = (*regs, aux[:5 if kind == 'mul' else 6])
        else:
            if selected is None:
                circuit.x(control)
            wires = ((control if selected is None else selected,), *regs,
                     aux[:4 if kind == 'neg' else 5])
        arithmetic = primitive(kind,n,p,inverse)
        circuit.append(arithmetic,qc_reg_from_bits(*wires,(borrowed,)),feedback)
        if kind not in ('mul','square') and selected is None:
            circuit.x(control)

    def polynomial(inverse=False):
        operations = [('square',(P,temp),False),
                      ('mul',(P,temp,L),False),('add',(L,F),False),('mul',(P,temp,L),True),
                      ('mul',(A,temp,L),False),('add',(L,F),False),('mul',(A,temp,L),True),
                      ('square',(P,temp),True),('add',(P,F),False)]
        for kind, regs, erase in (reversed(operations) if inverse else operations):
            call(kind,*regs,inverse=erase ^ inverse)

    def power(inverse=False):
        exponent = (p-1)//2
        for bit, source, target, erase in (reversed(steps) if inverse else steps):
            erase ^= inverse
            out = slots[target]
            digit = (exponent >> (n-1-bit)) & 1
            if source is None:
                if digit:
                    for x,y in zip(F,out):
                        circuit.cx(x,y)
                else:
                    circuit.x(out[0])
            elif digit:
                call('square',slots[source],temp)
                call('mul',temp,F,out,inverse=erase)
                call('square',slots[source],temp,inverse=True)
            else:
                call('square',slots[source],out,inverse=erase)

    def equal(word, value, flag):
        zeros = [q for i,q in enumerate(word) if not (value >> i)&1]
        for q in zeros:
            circuit.x(q)
        _mcx(circuit,tuple(word),flag,borrowed)
        for q in reversed(zeros):
            circuit.x(q)

    call('neg',A,P,selected=direction[0])
    polynomial()
    power()
    equal(L,1,legendre)
    equal(Q,p,finite)
    circuit.x(finite)
    circuit.cx(enable[0],failure[0])
    _mcx(circuit,(enable[0],legendre,finite),failure[0],borrowed)
    circuit.x(finite)
    equal(Q,p,finite)
    equal(L,1,legendre)
    power(True)
    polynomial(True)
    call('neg',A,P,selected=direction[0])
    circuit.freeze()
    return circuit
