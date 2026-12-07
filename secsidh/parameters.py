"""Public circuit construction parameters."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Parameters:
    p: int
    degrees: tuple[int, ...]
    rounds: int
    word_bits: int
    factor_rows: tuple[tuple[int, ...], ...]  # Row i factors (p + 1) / degrees[i].
    factor_bits: int
    cofactor_words: int  # Field-word budget including A, not action ancillas.
    legendre_checkpoints: int
    image_checkpoints: int


def standard_parameters() -> Parameters:
    """Standard short-exponent action from the agreed algorithm description."""
    from math import prod
    degrees = tuple(x for x in range(3, 374, 2)
                    if all(x % q for q in range(2, int(x**0.5) + 1))) + (587,)
    rows = []
    for ell in degrees:
        row = []
        for factor in sorted((2, 2, *(q for q in degrees if q != ell)), reverse=True):
            for index, value in enumerate(row):
                if value * factor < 1 << 15:
                    row[index] *= factor
                    break
            else:
                row.append(factor)
        row += [1] * (35-len(row))
        if len(row) != 35 or prod(row)*ell != 4*prod(degrees):
            raise ValueError('Invalid standard cofactor table')
        rows.append(tuple(row))
    return Parameters(4*prod(degrees)-1, degrees, 517, 512, tuple(rows), 15, 22, 15, 9)
