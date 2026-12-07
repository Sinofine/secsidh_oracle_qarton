"""Public cofactor scheduling. No quantum operations or resource estimates."""

from collections import deque
from dataclasses import dataclass, replace
from functools import cache
from itertools import count
from math import inf


@cache
def _search(length, capacity):
    """BFS over retained ladder pairs; vertex zero is a temporary root pair."""
    parents, distances = {0: None}, {0: 0}
    queue = deque([0])
    while queue:
        state = queue.popleft()
        for bit in range(length):
            if bit and not state & (1 << (bit - 1)):
                continue
            if (state | (1 << bit)).bit_count() + (bit == 0) > capacity:
                continue
            target = state ^ (1 << bit)
            if target not in parents:
                parents[target] = state, bit
                distances[target] = distances[state] + 1
                queue.append(target)
    return parents, distances


def _path(parents, state):
    bits = []
    while state:
        state, bit = parents[state]
        bits.append(bit)
    return tuple(reversed(bits))


@cache
def ladder_paths(bits, before, after):
    """Return pair toggles before/after the terminal write (MSB first).

    Both paths run from empty to the same retained-pair set. Execute the second
    in reverse after the terminal operation. Capacities are in pairs, not words.
    """
    if bits < 1 or min(before, after) < 0:
        raise ValueError("Invalid ladder length or pair capacity")
    if bits == 1:
        if min(before, after) < 1:
            raise ValueError("The terminal operation needs its temporary root pair")
        return (), ()
    left, dl = _search(bits - 1, before)
    right, dr = _search(bits - 1, after)
    reachable = (s for s in dl if s in dr and s & (1 << (bits - 2)))
    meeting = min(reachable, key=lambda s: (dl[s] + dr[s], s.bit_count(), s), default=None)
    if meeting is None:
        raise ValueError("Insufficient pair capacity")
    return _path(left, meeting), _path(right, meeting)


@dataclass(frozen=True)
class Step:
    """One placement/removal, addressed by coordinate-pool slots.

    bit=None prepares/clears (infinity, base) in two outputs; inputs is empty.
    Otherwise inputs is the retained predecessor pair; one output means terminal.
    erase selects explicit inverse arithmetic. This row is not a quantum gate.
    """

    factor: int
    bit: int | None
    base: int
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    erase: bool = False


def cofactor_schedule(factors, bits, word_budget):
    """Return the fixed schedule; coordinate slots 0/1 are external P/Q.

    word_budget includes five reserved words A, B, X, Z, t. The remaining words
    form the coordinate pool: P, Q, outer checkpoints and inner pairs. B is never
    borrowed; Q can be borrowed only before its final placement. EEA and control
    bits are outside this field-word budget. No claim of global gate optimality.
    """
    if factors < 1 or bits < 1 or word_budget < 7:
        raise ValueError("Invalid factor count, bit width or field-word budget")
    pool_words = word_budget - 5

    @cache
    def split(length, retained):
        try:
            prefix, cleanup = ladder_paths(
                bits, (pool_words - 1 - retained) // 2,
                (pool_words - 2 - retained) // 2,
            )
        except ValueError:
            return inf, None
        if length == 1:
            return 2 * (len(prefix) + len(cleanup)) + 1, None
        return min(
            (split(k, retained)[0] + split(length - k, retained + 1)[0]
             + split(k, retained + 1)[0], k)
            for k in range(1, length)
        )

    if split(factors, 0)[0] == inf:
        raise ValueError("No Bennett schedule fits this field-word budget")
    checkpoints = count(2)

    def outer(start, length, source, target, retained):
        if length == 1:
            return [(start, source, target)]
        _, k = split(length, retained)
        middle = next(checkpoints)
        return (outer(start, k, source, middle, retained)
                + outer(start + k, length - k, middle, target, retained + 1)
                + list(reversed(outer(start, k, source, middle, retained + 1))))

    values = count(1)
    live_outer, steps = {0: 0}, []
    for factor, source, target in outer(0, factors, 0, 1, 0):
        base = live_outer[source]
        erase = target in live_outer
        retained = len(live_outer) - 1
        after = retained + (-1 if erase else 1)
        prefix, cleanup = ladder_paths(
            bits, (pool_words - 1 - retained) // 2, (pool_words - 1 - after) // 2,
        )
        output = live_outer[target] if erase else next(values)
        pairs = {}

        def edge(bit, terminal=False):
            inputs = pairs[bit] if bit else (next(values), next(values))
            if not bit:
                steps.append(Step(factor, None, base, (), inputs))
            removing = erase if terminal else bit + 1 in pairs
            if terminal:
                outputs = (output,)
            elif removing:
                outputs = pairs.pop(bit + 1)
            else:
                outputs = pairs[bit + 1] = (next(values), next(values))
            steps.append(Step(factor, bit, base, inputs, outputs, removing))
            if not bit:
                steps.append(Step(factor, None, base, (), inputs, True))

        for bit in prefix:
            edge(bit)
        edge(bits - 1, terminal=True)
        if erase:
            del live_outer[target]
        else:
            live_outer[target] = output
        for bit in reversed(cleanup):
            edge(bit)
        assert not pairs
    assert set(live_outer) == {0, 1}

    # A value owns its slot through its removal operation, including all reads.
    intervals = {}
    for index, step in enumerate(steps):
        for value in (step.base, *step.inputs, *step.outputs):
            if value:
                intervals.setdefault(value, [index, index])[1] = index
    final = live_outer[1]
    intervals[final][1] = len(steps)
    mapping, occupied = {0: 0, final: 1}, {}
    for value, (start, end) in sorted(intervals.items(), key=lambda item: (item[1][0], item[0])):
        occupied = {slot: v for slot, v in occupied.items() if intervals[v][1] >= start}
        available = ([1] if end < intervals[final][0] else []) + list(range(2, pool_words))
        slot = 1 if value == final else next((s for s in available if s not in occupied), None)
        if slot is None or slot in occupied:
            raise ValueError("Physical coordinate allocation exceeds the budget")
        mapping[value] = slot
        occupied[slot] = value
    return tuple(replace(
        step, base=mapping[step.base], inputs=tuple(mapping[v] for v in step.inputs),
        outputs=tuple(mapping[v] for v in step.outputs),
    ) for step in steps)


def inverse_schedule(steps):
    """Reverse placements/removals; arithmetic must supply its explicit inverse."""
    return tuple(replace(step, erase=not step.erase) for step in reversed(steps))


@cache
def _power_split(length, spare):
    if length == 1:
        return 1, None
    if spare == 0:
        return inf, None
    return min((_power_split(k, spare)[0] + _power_split(k, spare - 1)[0]
                + _power_split(length-k, spare-1)[0], k)
               for k in range(1, length))


def power_schedule(length, checkpoints):
    """(bit, source, target, erase); source None is the unallocated constant 1.

    Slot 0 is the final output; slots 1..checkpoints are zero work words.
    A prefix may borrow the still-zero final output; its cleanup may not.
    """
    if length < 1 or checkpoints < 0:
        raise ValueError('Positive power length and nonnegative checkpoints required')
    if _power_split(length, checkpoints)[0] == inf:
        raise ValueError('Insufficient power checkpoints')

    def visit(count, source, target, spare, offset=0, erase=False):
        if count == 1:
            yield offset, source, target, erase
            return
        k = _power_split(count, len(spare))[1]
        middle, *rest = spare
        parts = [(k, source, middle, [target, *rest], offset, False),
                 (count-k, middle, target, rest, offset+k, False),
                 (k, source, middle, rest, offset, True)]
        if erase:
            parts = [(*part[:-1], not part[-1]) for part in reversed(parts)]
        for args in parts:
            yield from visit(*args)
    return tuple(visit(length, None, 0, list(range(1, checkpoints+1))))
