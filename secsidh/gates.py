"""Small shared reversible gate constructions."""
from functools import cache
from qarton.circuit import Circuit, qc_reg_from_bits


@cache
def _borrowed_mcx(width):
    """Keep the recursive decomposition shared instead of expanding every call."""
    c = Circuit()
    wires = c.add_input_output(width + 2)
    controls, target, spare = tuple(wires[:width]), wires[width], wires[width+1]
    cut = (width + 1)//2
    left, right = controls[:cut], controls[cut:]
    for _ in range(2):
        _mcx(c, left, spare, right[0])
        _mcx(c, (*right, spare), target, left[0])
    c.freeze()
    return c


def _mcx(circuit, controls, target, spare):
    """Exact multi-control X with one restored borrowed bit; no phase gates."""
    if len(controls) == 1:
        circuit.cx(controls[0], target)
    elif len(controls) == 2:
        circuit.ccx(*controls, target)
    else:
        circuit.append(_borrowed_mcx(len(controls)), qc_reg_from_bits(*controls,target,spare))
