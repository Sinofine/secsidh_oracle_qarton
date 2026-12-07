"""Select one enabled action from the short exponents."""
from functools import cache
from qarton.circuit import Circuit, qc_reg_from_bits
from .parameters import Parameters
from .gates import _mcx


@cache
def _build_add(width, inverse=False):
    """Ports (magnitude, counter, borrowed): add/subtract modulo 2**width."""
    circuit = Circuit()
    magnitude = circuit.add_input_output(width)
    counter = circuit.add_input_output(width)
    borrowed = circuit.add_input_output(1)[0]
    # Add controlled powers of two; reverse their order to subtract.
    indices = range(width - 1, -1, -1) if inverse else range(width)
    for k in indices:
        targets = range(k, width) if inverse else range(width - 1, k - 1, -1)
        for t in targets:
            _mcx(circuit, (magnitude[k], *counter[k:t]), counter[t], borrowed)
    circuit.freeze()
    return circuit


@cache
def _build_greater(width, value):
    """Ports (counter, flag, borrowed): XOR [counter > value] into flag."""
    circuit = Circuit()
    counter = circuit.add_input_output(width)
    flag = circuit.add_input_output(1)[0]
    borrowed = circuit.add_input_output(1)[0]
    # Terms identify the highest differing bit; restore the counter afterwards.
    for k in range(width - 1, -1, -1):
        if not (value >> k) & 1:
            _mcx(circuit, tuple(counter[k:]), flag, borrowed)
            circuit.x(counter[k])
    for k in range(width):
        if not (value >> k) & 1:
            circuit.x(counter[k])
    circuit.freeze()
    return circuit


def _build_selection(parameters: Parameters, iteration: int) -> Circuit:
    """Unitary ports (E, degree, direction, enable, scratch), unchanged in layout.

    Preserve E; from zero outputs select the interval containing iteration in
    the prefix sums of abs(E). Direction 0 is positive, 1 negative. Past the
    sum leave all outputs zero. Scratch is h+3 bits: h-bit prefix sum, two
    zero comparison flags and one borrowed bit restored to its initial value.
    Input promise sum(abs(E)) <= rounds prevents prefix overflow. The other
    scratch bits are cleared; inverse() clears the selection. No measurements.
    """
    if not parameters.degrees or not 0 <= iteration < parameters.rounds:
        raise ValueError("Selection needs nonempty degrees and 0 <= iteration < rounds")
    h = parameters.rounds.bit_length()
    count = len(parameters.degrees)
    circuit = Circuit()
    E = circuit.add_input_output(count * (h + 1))
    degree = circuit.add_input_output(max(1, (count - 1).bit_length()))
    direction = circuit.add_input_output(1)
    enable = circuit.add_input_output(1)
    scratch = circuit.add_input_output(h + 3)
    counter = scratch[:h]
    lower, upper, borrowed = scratch[h], scratch[h + 1], scratch[h + 2]

    def add(magnitude, inverse=False):
        circuit.append(_build_add(h, inverse), magnitude, counter,
                       qc_reg_from_bits(borrowed))

    def greater(flag):
        circuit.append(_build_greater(h, iteration), counter,
                       qc_reg_from_bits(flag), qc_reg_from_bits(borrowed))

    for i in range(count):
        magnitude = E[i * (h + 1):i * (h + 1) + h]
        sign = E[i * (h + 1) + h]
        circuit.x(lower)
        greater(lower)                         # prefix <= iteration
        add(magnitude)
        greater(upper)                         # iteration < prefix + magnitude
        for k in range(len(degree)):
            if (i >> k) & 1:
                circuit.ccx(lower, upper, degree[k])
        _mcx(circuit, (lower, upper, sign), direction[0], borrowed)
        circuit.ccx(lower, upper, enable[0])
        greater(upper)
        add(magnitude, inverse=True)
        greater(lower)
        circuit.x(lower)
        add(magnitude)

    for i in range(count - 1, -1, -1):
        add(E[i * (h + 1):i * (h + 1) + h], inverse=True)
    circuit.freeze()
    return circuit
