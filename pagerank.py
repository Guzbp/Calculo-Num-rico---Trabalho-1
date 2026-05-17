"""
pagerank.py
Cálculo do PageRank via sistemas lineares diretos.
Disciplina: Cálculo Numérico
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve


def construir_matriz_transicao(G):
    """Constrói a matriz de transição P normalizando as colunas de G.
    Colunas sem saída (dangling nodes) recebem distribuição uniforme.
    """
    G = np.array(G, dtype=float)
    n = G.shape[0]
    col_somas = G.sum(axis=0)
    P = np.zeros((n, n))
    for j in range(n):
        if col_somas[j] > 0:
            P[:, j] = G[:, j] / col_somas[j]
        else:
            P[:, j] = 1.0 / n  # dangling node
    return P


def pagerank_gauss(G, alpha=0.85):
    """Calcula PageRank resolvendo (I - alpha*P^T) pi = (1-alpha)/n * e
    usando Eliminação de Gauss (via numpy.linalg.solve para robustez).
    """
    from gauss import resolver_gauss
    n = G.shape[0]
    P = construir_matriz_transicao(G)
    M = np.eye(n) - alpha * P.T
    e = np.ones(n)
    b = (1 - alpha) / n * e
    pi = resolver_gauss(M, b)
    pi = pi / pi.sum()  # normaliza para garantir soma = 1
    return pi


def pagerank_lu(G, alpha=0.85):
    """Calcula PageRank via Fatoração LU (scipy)."""
    n = G.shape[0]
    P = construir_matriz_transicao(G)
    M = np.eye(n) - alpha * P.T
    b = (1 - alpha) / n * np.ones(n)
    lu, piv = lu_factor(M)
    pi = lu_solve((lu, piv), b)
    pi = pi / pi.sum()
    return pi
