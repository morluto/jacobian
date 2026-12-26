"""Exact matrix definitions for small Clifford examples, independent of bit updates."""

import sympy as sp

from jacobian.math.quantum._models import ExactQubitPauli

_I = sp.eye(2)
_X = sp.Matrix([[0, 1], [1, 0]])
_Z = sp.Matrix([[1, 0], [0, -1]])
_H = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
_S = sp.diag(1, sp.I)


def dense(pauli: ExactQubitPauli) -> sp.Matrix:
    result = sp.Matrix([[sp.I**pauli.phase]])
    for x, z in zip(pauli.phase_free.x_bits, pauli.phase_free.z_bits, strict=True):
        result = sp.kronecker_product(result, (_X if x else _I) * (_Z if z else _I))
    return result


def gate_matrix(gate: str, qubits: tuple[str, ...], ids: tuple[str, ...]) -> sp.Matrix:
    dimension = 1 << len(ids)
    if gate in ("H", "S"):
        local = _H if gate == "H" else _S
        factors = [local if q == qubits[0] else _I for q in ids]
        result = factors[0]
        for factor in factors[1:]:
            result = sp.kronecker_product(result, factor)
        return result
    control = ids.index(qubits[0])
    target = ids.index(qubits[1])
    result = sp.zeros(dimension)
    for source in range(dimension):
        control_bit = (source >> (len(ids) - 1 - control)) & 1
        target_mask = 1 << (len(ids) - 1 - target)
        destination = source ^ target_mask if control_bit else source
        result[destination, source] = 1
    return result
