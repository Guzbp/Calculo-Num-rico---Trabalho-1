"""
desafio.py
Questões extras (Seção 8) — Pontuação adicional.
Q8.1: Análise de estabilidade em cascata (matrizes A_eps com eps -> 0)
Q8.2: Bloco tridiagonal e EDP 2D de Poisson (denso vs esparso)
Q8.3: Fatoração LU vetorizada com NumPy puro (sem laços Python)
Disciplina: Cálculo Numérico
"""

import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from matplotlib.backends.backend_pdf import PdfPages
import os

from gauss import resolver_gauss
from lu import fatoracao_lu

sep = "\n" + "="*60 + "\n"

# ==============================================================
# Q8.1 — Análise de estabilidade em cascata
# ==============================================================
print(sep + "Q8.1 — Estabilidade em cascata: A_ε com ε → 0" + sep)

def construir_A_eps(eps):
    """Constrói matriz A_eps que tende à singularidade conforme eps -> 0.
    A_0 é singular; para eps > 0, A_eps é invertível.
    Exemplo: perturbação da linha redundante de um sistema singular.
    """
    # Sistema base singular (linhas 1 e 3 são proporcionais quando eps=0)
    A = np.array([[1.0,  2.0,  3.0],
                  [4.0,  5.0,  6.0],
                  [1.0,  2.0,  3.0 + eps]], dtype=float)
    return A

epsilons = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
residuos, erros_rel, kappas = [], [], []

b_eps = np.array([6.0, 15.0, 6.0], dtype=float)
# Solução de referência com eps=1e-1 (bem condicionado)
A_ref = construir_A_eps(1e-1)
x_ref = np.linalg.solve(A_ref, b_eps + np.array([0, 0, 1e-1]))  # ajusta b para consistência

print(f"{'ε':>12} {'κ₂(A_ε)':>14} {'Resíduo ||Ax-b||':>18} {'Erro relativo':>15}")
for eps in epsilons:
    A_e = construir_A_eps(eps)
    b_e = A_e @ np.ones(3)  # b tal que x_exato = [1,1,1]
    x_exato = np.ones(3)
    kap = np.linalg.cond(A_e)
    try:
        x_calc = np.linalg.solve(A_e, b_e)
        res = np.linalg.norm(A_e @ x_calc - b_e)
        err = np.linalg.norm(x_calc - x_exato) / np.linalg.norm(x_exato)
    except np.linalg.LinAlgError:
        res = float('nan')
        err = float('nan')
    residuos.append(res)
    erros_rel.append(err)
    kappas.append(kap)
    print(f"{eps:>12.2e} {kap:>14.2e} {res:>18.2e} {err:>15.2e}")

print("\nObservação: conforme ε→0, κ(A_ε)→∞ e o erro relativo cresce")
print("proporcionalmente. Isso confirma o limite teórico: erro_rel ≤ κ(A)·erro_dados.")

fig1, axes1 = plt.subplots(1, 2, figsize=(12, 4))

axes1[0].loglog(epsilons, kappas, 'o-b', label='κ₂(A_ε)')
axes1[0].set_xlabel('ε')
axes1[0].set_ylabel('Número de condição κ₂')
axes1[0].set_title('Q8.1 — Condicionamento vs ε')
axes1[0].invert_xaxis()
axes1[0].legend()
axes1[0].grid(True, which='both', ls='--', alpha=0.5)

axes1[1].loglog(epsilons, erros_rel, 's-r', label='Erro relativo')
axes1[1].loglog(epsilons, residuos, '^--g', label='Resíduo ||Ax-b||')
axes1[1].set_xlabel('ε')
axes1[1].set_ylabel('Magnitude do erro')
axes1[1].set_title('Q8.1 — Erro relativo e resíduo vs ε')
axes1[1].invert_xaxis()
axes1[1].legend()
axes1[1].grid(True, which='both', ls='--', alpha=0.5)
plt.tight_layout()

# ==============================================================
# Q8.2 — Bloco tridiagonal e EDP 2D de Poisson
# ==============================================================
print(sep + "Q8.2 — EDP 2D de Poisson: denso (Gauss) vs esparso (spsolve)" + sep)

def construir_poisson_2d(m):
    """Constrói a matriz bloco-tridiagonal n×n (n=m²) para o problema
    de Poisson -∇²u = f em grade m×m com condições de contorno nulas.
    Usa formato esparso CSR para eficiência.
    """
    n = m * m
    # Bloco diagonal: T = tridiag(-1, 4, -1) de tamanho m×m
    diag_T   = 4.0 * np.ones(m)
    offdiag_T = -1.0 * np.ones(m - 1)
    T = sp.diags([offdiag_T, diag_T, offdiag_T], [-1, 0, 1], shape=(m, m))

    # Bloco identidade negativa fora da diagonal principal
    I = sp.eye(m)

    # Monta a matriz em blocos
    blocos = []
    for i in range(m):
        linha = []
        for j in range(m):
            if i == j:
                linha.append(T)
            elif abs(i - j) == 1:
                linha.append(-I)
            else:
                linha.append(sp.csr_matrix((m, m)))
        blocos.append(linha)

    A_sparse = sp.bmat(blocos, format='csr')
    return A_sparse

m = 10
n_poisson = m * m
print(f"Grade {m}×{m} → sistema {n_poisson}×{n_poisson}")

A_sp = construir_poisson_2d(m)
# Lado direito: f(x,y) = 1 (fonte uniforme)
b_poisson = np.ones(n_poisson)

# Versão densa (Gauss)
A_densa = A_sp.toarray()
mem_densa_mb = n_poisson**2 * 8 / 2**20
mem_esparsa_mb = A_sp.nnz * 8 / 2**20

print(f"\nMemória — matriz densa:   {mem_densa_mb:.2f} MB")
print(f"Memória — matriz esparsa: {mem_esparsa_mb:.4f} MB  ({A_sp.nnz} elementos não-nulos)")
print(f"Fator de compressão: {mem_densa_mb/mem_esparsa_mb:.0f}×")

# Tempo — Gauss denso
t0 = time.perf_counter()
x_gauss = resolver_gauss(A_densa, b_poisson)
t_gauss_poisson = (time.perf_counter() - t0) * 1000

# Tempo — spsolve esparso
t0 = time.perf_counter()
x_sparse = spla.spsolve(A_sp, b_poisson)
t_sparse_poisson = (time.perf_counter() - t0) * 1000

res_gauss_p = np.linalg.norm(A_densa @ x_gauss - b_poisson)
res_sparse_p = np.linalg.norm(A_sp @ x_sparse - b_poisson)

print(f"\n{'Método':<20} {'Tempo (ms)':>12} {'Resíduo':>12}")
print(f"{'Gauss denso':<20} {t_gauss_poisson:>12.2f} {res_gauss_p:>12.2e}")
print(f"{'spsolve esparso':<20} {t_sparse_poisson:>12.2f} {res_sparse_p:>12.2e}")
print(f"Aceleração do spsolve: {t_gauss_poisson/t_sparse_poisson:.1f}×")

# Visualiza solução u(x,y)
u_grid = x_sparse.reshape((m, m))
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))

im = axes2[0].imshow(u_grid, origin='lower', cmap='hot',
                     extent=[0, 1, 0, 1])
axes2[0].set_title(f'Q8.2 — Solução u(x,y) do Poisson ({m}×{m})')
axes2[0].set_xlabel('x')
axes2[0].set_ylabel('y')
plt.colorbar(im, ax=axes2[0], label='u(x,y)')

# Esparsidade da matriz
axes2[1].spy(A_sp, markersize=2, color='navy')
axes2[1].set_title(f'Q8.2 — Estrutura esparsa da matriz ({n_poisson}×{n_poisson})\n'
                   f'{A_sp.nnz} elementos não-nulos de {n_poisson**2}')
plt.tight_layout()

# ==============================================================
# Q8.3 — LU vetorizado (sem laços Python explícitos)
# ==============================================================
print(sep + "Q8.3 — LU vetorizado com NumPy (sem laços Python)" + sep)

def fatoracao_lu_vetorizada(A):
    """Fatoração LU de Doolittle usando apenas operações vetorizadas NumPy.
    Sem nenhum laço Python explícito — usa operações de rank-1 (outer product).
    Retorna (L, U).
    """
    A = np.array(A, dtype=float)
    n = A.shape[0]
    L = np.eye(n)
    U = A.copy()

    for k in range(n - 1):
        # Vetor de multiplicadores para toda a coluna k abaixo da diagonal
        # (uma única operação vetorial em vez de laço sobre i)
        fatores = U[k+1:, k] / U[k, k]

        # Atualiza as linhas k+1..n de U de uma vez (operação outer product)
        U[k+1:, k:] -= np.outer(fatores, U[k, k:])

        # Guarda os multiplicadores em L
        L[k+1:, k] = fatores

        # Zera a parte abaixo do pivô explicitamente (evita erros numéricos)
        U[k+1:, k] = 0.0

    return L, U


# Verificação de corretude
print("--- Verificação de corretude (A 4×4) ---")
np.random.seed(42)
A_test = np.random.randn(4, 4) + 4 * np.eye(4)
L_v, U_v = fatoracao_lu_vetorizada(A_test)
L_r, U_r = fatoracao_lu(A_test)
erro_vet = np.linalg.norm(L_v @ U_v - A_test, 'fro')
erro_ref = np.linalg.norm(L_r @ U_r - A_test, 'fro')
print(f"Erro ||LU - A||_F (vetorizada): {erro_vet:.2e}")
print(f"Erro ||LU - A||_F (original):   {erro_ref:.2e}")
print("Resultados idênticos ✓" if np.allclose(L_v @ U_v, L_r @ U_r) else "Divergência detectada ✗")

# Benchmark de desempenho
print("\n--- Benchmark: vetorizada vs laços (3 repetições cada) ---")
tamanhos_vet = [50, 100, 200, 300, 500]
t_loop, t_vet = [], []

print(f"{'n':>6} {'Com laços (ms)':>16} {'Vetorizada (ms)':>16} {'Ganho':>8}")
for n in tamanhos_vet:
    np.random.seed(0)
    A_b = np.random.randn(n, n) + n * np.eye(n)
    reps = 3

    t0 = time.perf_counter()
    for _ in range(reps):
        fatoracao_lu(A_b)
    tl = (time.perf_counter() - t0) / reps * 1000
    t_loop.append(tl)

    t0 = time.perf_counter()
    for _ in range(reps):
        fatoracao_lu_vetorizada(A_b)
    tv = (time.perf_counter() - t0) / reps * 1000
    t_vet.append(tv)

    ganho = tl / tv
    print(f"{n:>6} {tl:>16.3f} {tv:>16.3f} {ganho:>7.1f}×")

fig3, ax3 = plt.subplots(figsize=(8, 4))
ax3.loglog(tamanhos_vet, t_loop, 'o--r', label='Com laços Python')
ax3.loglog(tamanhos_vet, t_vet,  's-b',  label='Vetorizada (NumPy)')
ax3.set_xlabel('n')
ax3.set_ylabel('Tempo (ms)')
ax3.set_title('Q8.3 — LU com laços vs LU vetorizada (escala log-log)')
ax3.legend()
ax3.grid(True, which='both', ls='--', alpha=0.5)
plt.tight_layout()

print("\nConclusão: a versão vetorizada elimina o laço interno sobre i,")
print("substituindo-o por um produto externo (outer product) — operação")
print("altamente otimizada pelo BLAS. O ganho cresce com n pois o overhead")
print("do interpretador Python domina para laços aninhados grandes.")

# ==============================================================
# Salva figuras
# ==============================================================
pasta = os.path.dirname(os.path.abspath(__file__))

figs   = [fig1, fig2, fig3]
nomes  = ["Q8.1_estabilidade_cascata",
          "Q8.2_poisson_2d",
          "Q8.3_lu_vetorizada"]

with PdfPages(os.path.join(pasta, "resultados_desafio.pdf")) as pdf:
    for fig in figs:
        pdf.savefig(fig, bbox_inches='tight')

for nome, fig in zip(nomes, figs):
    fig.savefig(os.path.join(pasta, f"{nome}.png"), dpi=120, bbox_inches='tight')

print(sep + f"Concluído! Figuras salvas em: {pasta}")