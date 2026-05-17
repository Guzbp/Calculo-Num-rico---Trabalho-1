"""
gauss.py
Eliminação de Gauss com pivoteamento parcial e substituição retroativa.
Disciplina: Cálculo Numérico
"""

import numpy as np


def gauss(A, b):
    """Eliminação de Gauss com pivoteamento parcial.
    Retorna (A_triangular, b_modificado).
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    for k in range(n - 1):
        # Pivoteamento parcial: busca maior |a_ik| abaixo da linha k
        p = np.argmax(np.abs(A[k:, k])) + k
        A[[k, p]] = A[[p, k]]
        b[[k, p]] = b[[p, k]]

        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]  # multiplicador
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]

    return A, b


def gauss_sem_pivot(A, b):
    """Eliminação de Gauss SEM pivoteamento (para fins de comparação).
    Retorna (A_triangular, b_modificado).
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    for k in range(n - 1):
        if abs(A[k, k]) < 1e-12:
            raise ValueError(f"Pivô nulo ou muito pequeno na coluna {k}: {A[k,k]:.4e}")
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]

    return A, b


def subst_retro(A, b):
    """Substituição retroativa para sistema triangular superior."""
    n = len(b)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
    return x


def resolver_gauss(A, b):
    """Pipeline completo: Gauss com pivoteamento + substituição retroativa."""
    Au, bu = gauss(A, b)
    return subst_retro(Au, bu)


def resolver_gauss_sem_pivot(A, b):
    """Pipeline completo: Gauss SEM pivoteamento + substituição retroativa."""
    Au, bu = gauss_sem_pivot(A, b)
    return subst_retro(Au, bu)


def gauss_com_deteccao_singularidade(A, b, limiar=1e-12):
    """Gauss com pivoteamento e detecção de singularidade.
    Lança ValueError se o sistema for singular (|akk| < limiar).
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    for k in range(n - 1):
        p = np.argmax(np.abs(A[k:, k])) + k
        A[[k, p]] = A[[p, k]]
        b[[k, p]] = b[[p, k]]

        if abs(A[k, k]) < limiar:
            raise ValueError(
                f"Sistema singular detectado: pivô |a_{k}{k}| = {abs(A[k,k]):.4e} < {limiar:.4e}"
            )

        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]

    if abs(A[n-1, n-1]) < limiar:
        raise ValueError(
            f"Sistema singular detectado: pivô |a_{n-1}{n-1}| = {abs(A[n-1,n-1]):.4e} < {limiar:.4e}"
        )

    return subst_retro(A, b)
