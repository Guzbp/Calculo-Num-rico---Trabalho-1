"""
main.py
Plano de Investigação — Sistemas Lineares: Métodos Diretos em Python
Disciplina: Cálculo Numérico
Executa e exibe todos os resultados das seções 1 a 7.
"""

import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import hilbert, lu as scipy_lu, lu_factor, lu_solve

from gauss import (resolver_gauss, resolver_gauss_sem_pivot,
                   gauss, gauss_com_deteccao_singularidade)
from lu import fatoracao_lu, subst_prog, subst_retro, resolver_lu
from cholesky import cholesky, resolver_cholesky
from thomas import thomas, montar_tridiagonal
from condicao import experimento_hilbert, perturbar_b
from pagerank import construir_matriz_transicao, pagerank_gauss, pagerank_lu

sep = "\n" + "="*60 + "\n"

# ==============================================================
# SEÇÃO 1 — Eliminação de Gauss e Pivoteamento
# ==============================================================
print(sep + "SEÇÃO 1 — Eliminação de Gauss e Pivoteamento" + sep)

# Q1.1 — Verificação básica
print("--- Q1.1: Verificação básica ---")
A = np.array([[3, 2,  4],
              [1, 1,  2],
              [4, 3, -2]], dtype=float)
b = np.array([1, 2, 3], dtype=float)

x = resolver_gauss(A, b)
residuo = np.linalg.norm(A @ x - b)
print(f"Solução x = {x}")
print(f"Solução esperada: [-3,  5,  0]")
print(f"Resíduo ||Ax - b||_2 = {residuo:.2e}")
print("Interpretação: resíduo ~0 indica solução numericamente exata.")

# Q1.2 — Matriz U após eliminação
print("\n--- Q1.2: Matriz triangular superior U ---")
Au, bu = gauss(A.copy(), b.copy())
print("Matriz U (triangular superior após eliminação):")
print(np.array2string(Au, precision=4, suppress_small=True))
print("(A linha com maior pivô na coluna 0 foi trocada pelo pivoteamento)")

# Q1.3 — Efeito do pivoteamento (float32)
print("\n--- Q1.3: Efeito do pivoteamento em sistema mal-condicionado ---")
for eps in [0.0003]:
    A_mal = np.array([[eps, 3.0],
                      [1.0, 1.0]], dtype=np.float32)
    b_mal = np.array([2.0001, 1.0], dtype=np.float32)
    x_exato = np.array([1/3, 2/3], dtype=np.float64)

    # Sem pivoteamento
    try:
        x_sp = resolver_gauss_sem_pivot(A_mal.astype(float), b_mal.astype(float))
        e1_sp = abs(x_sp[0] - x_exato[0]) / abs(x_exato[0])
        e2_sp = abs(x_sp[1] - x_exato[1]) / abs(x_exato[1])
    except Exception as ex:
        x_sp = [float('nan'), float('nan')]
        e1_sp = e2_sp = float('nan')

    # Com pivoteamento parcial
    x_cp = resolver_gauss(A_mal.astype(float), b_mal.astype(float))
    e1_cp = abs(x_cp[0] - x_exato[0]) / abs(x_exato[0])
    e2_cp = abs(x_cp[1] - x_exato[1]) / abs(x_exato[1])

    print(f"{'Método':<22} {'x1 calc':>12} {'Erro rel x1':>14} {'Erro rel x2':>14}")
    print(f"{'Sem pivoteamento':<22} {x_sp[0]:>12.6f} {e1_sp:>14.4e} {e2_sp:>14.4e}")
    print(f"{'Com piv. parcial':<22} {x_cp[0]:>12.6f} {e1_cp:>14.4e} {e2_cp:>14.4e}")
    print("Explicação: sem pivoteamento, dividir por a11≈0.0003 amplifica o erro de")
    print("arredondamento do float32. O pivoteamento escolhe a11=1 como pivô, evitando")
    print("a divisão por número pequeno e reduzindo drasticamente o erro.")

# Q1.4 — Variação de a11 (log-log)
print("\n--- Q1.4: Erro x a11 (log-log) ---")
a11_vals = [1e-1, 1e-3, 1e-6, 1e-9]
erros_sp, erros_cp = [], []
for a11 in a11_vals:
    A_v = np.array([[a11, 3.0], [1.0, 1.0]], dtype=np.float32)
    b_v = np.array([a11 + 2.0, 1.0], dtype=np.float32)
    x_exato_v = np.array([2.0/3.0, (1.0 - 2.0*a11/3.0)], dtype=np.float64)

    # Com pivoteamento
    xcp = resolver_gauss(A_v.astype(float), b_v.astype(float))
    erros_cp.append(abs(xcp[0] - x_exato_v[0]) / (abs(x_exato_v[0]) + 1e-30))

    # Sem pivoteamento
    try:
        xsp = resolver_gauss_sem_pivot(A_v.astype(float), b_v.astype(float))
        erros_sp.append(abs(xsp[0] - x_exato_v[0]) / (abs(x_exato_v[0]) + 1e-30))
    except:
        erros_sp.append(float('nan'))

fig1, ax1 = plt.subplots(figsize=(7, 4))
ax1.loglog(a11_vals, erros_sp, 'o--r', label='Sem pivoteamento')
ax1.loglog(a11_vals, erros_cp, 's-b', label='Com piv. parcial')
ax1.set_xlabel('a₁₁')
ax1.set_ylabel('Erro relativo em x₁')
ax1.set_title('Q1.4 — Erro relativo × a₁₁ (escala log-log)')
ax1.legend()
ax1.grid(True, which='both', ls='--', alpha=0.5)

# Q1.5 — Sistema singular
print("\n--- Q1.5: Sistema singular ---")
A_sing = np.array([[ 1, -3,  1],
                   [ 6,-18,  4],
                   [-1,  3, -1]], dtype=float)
b_sing = np.array([1, 2, 4], dtype=float)
try:
    x_sing = gauss_com_deteccao_singularidade(A_sing, b_sing)
    print(f"Solução: {x_sing}")
except ValueError as e:
    print(f"Singularidade detectada: {e}")

# ==============================================================
# SEÇÃO 2 — Fatoração LU (Doolittle)
# ==============================================================
print(sep + "SEÇÃO 2 — Fatoração LU (Doolittle)" + sep)

# Q2.1
print("--- Q2.1: Construção e verificação LU ---")
A2 = np.array([[ 2,  1, 1],
               [ 4, -6, 0],
               [-2,  7, 2]], dtype=float)
L, U = fatoracao_lu(A2)
erro_fat = np.linalg.norm(L @ U - A2, 'fro')
print("L =")
print(np.array2string(L, precision=4, suppress_small=True))
print("U =")
print(np.array2string(U, precision=4, suppress_small=True))
print(f"Erro de fatoração ||LU - A||_F = {erro_fat:.2e}")

# Q2.2 — Dois lados direitos
print("\n--- Q2.2: Resolução com dois lados direitos (L e U reutilizados) ---")
b1 = np.array([1, 2, 3], dtype=float)
b2 = np.array([0, 1,-1], dtype=float)
L, U = fatoracao_lu(A2)
for bi, nome in [(b1, "b1"), (b2, "b2")]:
    y = subst_prog(L, bi)
    xi = subst_retro(U, y)
    res = np.linalg.norm(A2 @ xi - bi)
    print(f"  x_{nome} = {xi}  |  Resíduo = {res:.2e}")

# Q2.3 — Vantagem com múltiplos b
print("\n--- Q2.3: Gauss repetido vs. LU reutilizado (n=200, k=50) ---")
np.random.seed(42)
n200, k50 = 200, 50
A200 = np.random.randn(n200, n200)
Bs = [np.random.randn(n200) for _ in range(k50)]

t0 = time.perf_counter()
for bi in Bs:
    resolver_gauss(A200, bi)
t_gauss = time.perf_counter() - t0

t0 = time.perf_counter()
L200, U200 = fatoracao_lu(A200)
for bi in Bs:
    y = subst_prog(L200, bi)
    subst_retro(U200, y)
t_lu = time.perf_counter() - t0

print(f"{'Estratégia':<22} {'Tempo total (s)':>16} {'Tempo/sistema (ms)':>20}")
print(f"{'Gauss repetido':<22} {t_gauss:>16.4f} {t_gauss/k50*1000:>20.4f}")
print(f"{'LU reutilizado':<22} {t_lu:>16.4f} {t_lu/k50*1000:>20.4f}")
print(f"Fator de aceleração: {t_gauss/t_lu:.1f}×")
print("Justificativa: a fatoração LU custa O(n³) uma única vez; cada resolução")
print("subsequente custa apenas O(n²) (duas substituições triangulares).")

# Q2.4 — PLU com scipy
print("\n--- Q2.4: Fatoração PLU (scipy) ---")
A_plu = np.array([[0, 1], [2, 3]], dtype=float)
try:
    L_f, U_f = fatoracao_lu(A_plu)
    print("fatoracao_lu sem pivoteamento: sem erro (mas pode ser instável)")
except Exception as e:
    print(f"fatoracao_lu falhou: {e}")

P_s, L_s, U_s = scipy_lu(A_plu)
print(f"scipy P =\n{P_s}")
print(f"scipy L =\n{L_s}")
print(f"scipy U =\n{U_s}")
print("Papel de P: reordena as linhas de A para garantir pivôs não-nulos.")
print("Para resolver Ax=b: como PA=LU, resolve-se Ly=Pb e depois Ux=y.")

# ==============================================================
# SEÇÃO 3 — Fatoração de Cholesky
# ==============================================================
print(sep + "SEÇÃO 3 — Fatoração de Cholesky" + sep)

# Q3.1 — Identificando SPD
print("--- Q3.1: Identificando matrizes SPD ---")
A1_ch = np.array([[4, 2], [2, 3]], dtype=float)
A2_ch = np.array([[1, 2], [2, 1]], dtype=float)
A3_ch = np.array([[4, 2, 2], [2, 3, 0], [2, 0, 3]], dtype=float)

for nome, mat in [("A1", A1_ch), ("A2", A2_ch), ("A3", A3_ch)]:
    autovalores = np.linalg.eigvalsh(mat)
    try:
        L_ch = cholesky(mat)
        resultado = "SPD ✓"
    except ValueError as e:
        resultado = f"Não SPD ✗ ({e})"
    print(f"  {nome}: autovalores = {autovalores}  →  {resultado}")

print("Critério SPD: todos os autovalores devem ser estritamente positivos.")

# Q3.2 — Cholesky vs LU (custo)
print("\n--- Q3.2: Cholesky vs LU — tempos ---")
tamanhos = [50, 100, 200, 500]
t_chol, t_lu_list = [], []
for n in tamanhos:
    np.random.seed(7)
    B = np.random.randn(n, n)
    A_spd = B.T @ B + n * np.eye(n)
    b_spd = np.random.randn(n)

    t0 = time.perf_counter()
    for _ in range(3):
        cholesky(A_spd)
    t_chol.append((time.perf_counter() - t0) / 3)

    t0 = time.perf_counter()
    for _ in range(3):
        fatoracao_lu(A_spd)
    t_lu_list.append((time.perf_counter() - t0) / 3)

print(f"{'n':>5} {'Cholesky (s)':>14} {'LU (s)':>12} {'Razão LU/Chol':>14}")
for i, n in enumerate(tamanhos):
    razao = t_lu_list[i] / t_chol[i] if t_chol[i] > 0 else float('nan')
    print(f"{n:>5} {t_chol[i]:>14.4f} {t_lu_list[i]:>12.4f} {razao:>14.2f}×")

fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.loglog(tamanhos, t_chol, 'o-b', label='Cholesky')
ax2.loglog(tamanhos, t_lu_list, 's--r', label='LU (Doolittle)')
ax2.set_xlabel('n')
ax2.set_ylabel('Tempo (s)')
ax2.set_title('Q3.2 — Cholesky vs LU (escala log-log)')
ax2.legend()
ax2.grid(True, which='both', ls='--', alpha=0.5)

# Q3.3 — Regressão linear via Cholesky
print("\n--- Q3.3: Regressão linear via equações normais (Cholesky) ---")
np.random.seed(0)
n_obs, p = 100, 5
X = np.hstack([np.ones((n_obs, 1)), np.random.randn(n_obs, p - 1)])
beta_star = np.array([2, -1, 3, 0.5, -2])
eps = 0.5 * np.random.randn(n_obs)
y = X @ beta_star + eps

XtX = X.T @ X
Xty = X.T @ y
beta_chol, _ = resolver_cholesky(XtX, Xty)
beta_lstsq, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

print(f"{'Parâmetro':<12} {'β* (real)':>10} {'Cholesky':>12} {'lstsq':>12}")
for j in range(p):
    print(f"{'β'+str(j):<12} {beta_star[j]:>10.4f} {beta_chol[j]:>12.4f} {beta_lstsq[j]:>12.4f}")

# ==============================================================
# SEÇÃO 4 — Algoritmo de Thomas
# ==============================================================
print(sep + "SEÇÃO 4 — Algoritmo de Thomas" + sep)

# Q4.1
print("--- Q4.1: Sistema tridiagonal 5×5 ---")
n5 = 5
b_diag = [4.0] * n5
a_sub  = [-1.0] * (n5 - 1)
c_sup  = [-1.0] * (n5 - 1)
d_rhs  = [1.0, 0.0, 0.0, 0.0, 1.0]

x4 = thomas(a_sub, b_diag, c_sup, d_rhs)
A_tri = montar_tridiagonal(a_sub, b_diag, c_sup)
res4 = np.linalg.norm(A_tri @ x4 - np.array(d_rhs))
print(f"Solução x = {x4}")
print(f"Resíduo = {res4:.2e}")
print("Este sistema surge na discretização por diferenças finitas de")
print("equações diferenciais ordinárias de 2ª ordem (ex: -u'' = f).")

# Q4.2 — Thomas vs Gauss (escalonamento)
print("\n--- Q4.2: Thomas vs Gauss — escalonamento ---")
ns_tri = [100, 500, 1000, 5000, 10000]
t_thomas, t_gauss_tri = [], []

for n in ns_tri:
    b_d = [4.0] * n
    a_s = [-1.0] * (n - 1)
    c_s = [-1.0] * (n - 1)
    d_r = [1.0] * n

    t0 = time.perf_counter()
    thomas(a_s, b_d, c_s, d_r)
    t_thomas.append((time.perf_counter() - t0) * 1000)

    if n <= 1000:
        A_d = montar_tridiagonal(a_s, b_d, c_s)
        b_d_arr = np.array(d_r)
        t0 = time.perf_counter()
        resolver_gauss(A_d, b_d_arr)
        t_gauss_tri.append((time.perf_counter() - t0) * 1000)
    else:
        t_gauss_tri.append(float('nan'))

razao_teorica = {100: "(n_gauss/n_thomas)", 500: "~125×", 1000: "~1000×",
                 5000: ">10000×", 10000: ">100000×"}

print(f"{'n':>7} {'Thomas (ms)':>12} {'Gauss (ms)':>12} {'Razão':>10}")
for i, n in enumerate(ns_tri):
    g = f"{t_gauss_tri[i]:.2f}" if not np.isnan(t_gauss_tri[i]) else "N/A (mem)"
    r = f"{t_gauss_tri[i]/t_thomas[i]:.1f}×" if not np.isnan(t_gauss_tri[i]) else "—"
    print(f"{n:>7} {t_thomas[i]:>12.4f} {g:>12} {r:>10}")

fig3, ax3 = plt.subplots(figsize=(7, 4))
ax3.loglog(ns_tri, t_thomas, 'o-b', label='Thomas O(n)')
ns_gauss_plot = [ns_tri[i] for i in range(3)]
tg_plot = [t_gauss_tri[i] for i in range(3)]
ax3.loglog(ns_gauss_plot, tg_plot, 's--r', label='Gauss O(n³)')
ax3.set_xlabel('n')
ax3.set_ylabel('Tempo (ms)')
ax3.set_title('Q4.2 — Thomas vs Gauss (escala log-log)')
ax3.legend()
ax3.grid(True, which='both', ls='--', alpha=0.5)

# Q4.3 — Memória
print("\n--- Q4.3: Uso de memória ---")
n_mem = 10000
mem_densa = n_mem**2 * 8 / 2**20
mem_tri   = 3 * n_mem * 8 / 2**20
print(f"Matriz densa {n_mem}×{n_mem} (float64): {mem_densa:.1f} MB")
print(f"Representação tridiagonal (3 vetores): {mem_tri:.4f} MB")
print(f"Razão: {mem_densa/mem_tri:.0f}× menos memória com a representação tridiagonal.")
print("Para aplicações reais (ex: EDP em grades grandes), a representação")
print("esparsa é indispensável — a matriz densa simplesmente não cabe em memória.")

# ==============================================================
# SEÇÃO 5 — Custo Computacional Empírico
# ==============================================================
print(sep + "SEÇÃO 5 — Custo Computacional Empírico" + sep)

# Q5.1 — Lei de escala
print("--- Q5.1: Ajuste de lei de potência T(n) = c·n^α ---")
ns5 = [10, 20, 50, 100, 200, 500]
tempos5 = []
for n in ns5:
    np.random.seed(1)
    A_r = np.random.randn(n, n) + n * np.eye(n)
    b_r = np.random.randn(n)
    repeticoes = max(1, 200 // n)
    t0 = time.perf_counter()
    for _ in range(repeticoes):
        resolver_gauss(A_r, b_r)
    tempos5.append((time.perf_counter() - t0) / repeticoes)

log_n = np.log(ns5)
log_t = np.log(tempos5)
coefs = np.polyfit(log_n, log_t, 1)
alpha = coefs[0]
print(f"Expoente ajustado α = {alpha:.2f}  (teórico: 3.00)")

fig4, ax4 = plt.subplots(figsize=(7, 4))
ax4.loglog(ns5, tempos5, 'o-b', label='Medido')
n_fit = np.linspace(ns5[0], ns5[-1], 100)
ax4.loglog(n_fit, np.exp(coefs[1]) * n_fit**alpha, '--r',
           label=f'Ajuste: T∝n^{alpha:.2f}')
ax4.set_xlabel('n')
ax4.set_ylabel('Tempo (s)')
ax4.set_title('Q5.1 — Lei de escala da Eliminação de Gauss')
ax4.legend()
ax4.grid(True, which='both', ls='--', alpha=0.5)

# Q5.2 — Comparação com previsão teórica
print("\n--- Q5.2: Tempo medido vs. previsão teórica ---")
n_ref = 200
flops_ref = 2 * n_ref**3 / 3
np.random.seed(1)
A_ref = np.random.randn(n_ref, n_ref) + n_ref * np.eye(n_ref)
b_ref = np.random.randn(n_ref)
t0 = time.perf_counter()
reps = 5
for _ in range(reps):
    resolver_gauss(A_ref, b_ref)
t_med = (time.perf_counter() - t0) / reps

# Estima R (flops/s) via loop Python simples
vec = np.random.randn(n_ref)
t0 = time.perf_counter()
for _ in range(n_ref):
    _ = vec @ vec
R_est = n_ref**2 / (time.perf_counter() - t0)
T_teo = flops_ref / R_est
eficiencia = t_med / T_teo if T_teo > 0 else float('nan')
print(f"T medido   = {t_med*1000:.3f} ms")
print(f"T teórico  = {T_teo*1000:.3f} ms  (R ≈ {R_est:.2e} flops/s)")
print(f"Eficiência = Tmed/Tteo = {eficiencia:.2f}")
print("Eficiência > 1 indica que Python puro é mais lento que o loop teórico;")
print("overhead de interpretação, cache e alocações explicam a diferença.")

# Q5.3 — Comparação de métodos (n=300, SPD)
print("\n--- Q5.3: Comparação Gauss vs LU vs Cholesky vs numpy (n=300, SPD) ---")
np.random.seed(5)
n300 = 300
B300 = np.random.randn(n300, n300)
A300 = B300.T @ B300 + n300 * np.eye(n300)
b300 = np.random.randn(n300)

metodos = {
    "Gauss c/ piv.": lambda: resolver_gauss(A300, b300),
    "LU Doolittle":  lambda: resolver_lu(A300, b300),
    "Cholesky":      lambda: resolver_cholesky(A300, b300),
    "numpy.linalg":  lambda: np.linalg.solve(A300, b300),
}
flops_n3 = 2 * n300**3 / 3

print(f"{'Método':<18} {'Tempo (ms)':>12} {'Flops teóricos':>16} {'Razão/Cholesky':>16}")
tempos_met = {}
for nome, fn in metodos.items():
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    tempos_met[nome] = (time.perf_counter() - t0) / reps * 1000

t_chol_ref = tempos_met["Cholesky"]
for nome, t in tempos_met.items():
    razao = t / t_chol_ref
    print(f"{nome:<18} {t:>12.3f} {flops_n3:>16.2e} {razao:>16.2f}×")
print("NumPy usa LAPACK (Fortran otimizado + BLAS): muito mais rápido que Python puro.")

# ==============================================================
# SEÇÃO 6 — Condicionamento e Sensibilidade
# ==============================================================
print(sep + "SEÇÃO 6 — Condicionamento e Sensibilidade" + sep)

# Q6.1 — Matriz de Hilbert
print("--- Q6.1: Matriz de Hilbert ---")
print(f"{'n':>4} {'κ₂(Hn)':>14} {'Erro relativo':>15} {'Dígitos corretos':>18}")
for n in [4, 6, 8, 10, 12]:
    kappa, erro = experimento_hilbert(n)
    digitos = max(0, 16 - np.log10(kappa)) if kappa > 0 else 16
    conf = "⚠ NÃO CONFIÁVEL" if digitos < 1 else ""
    print(f"{n:>4} {kappa:>14.2e} {erro:>15.2e} {digitos:>18.1f}  {conf}")
print("A partir de n≈10-12 o resultado torna-se completamente não confiável.")

# Q6.2 — Amplificação de erros
print("\n--- Q6.2: Amplificação de erros ---")
np.random.seed(0)
H6 = hilbert(6)
I6 = np.eye(6)
b6 = H6 @ np.ones(6)

fig5, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, mat, nome in [(axes[0], H6, "H₆"), (axes[1], I6, "I₆")]:
    amps = perturbar_b(mat, mat @ np.ones(6))
    kap = np.linalg.cond(mat)
    ax.hist(amps, bins=20, color='steelblue', edgecolor='k')
    ax.axvline(kap, color='r', ls='--', label=f'κ = {kap:.2e}')
    ax.set_xlabel('Amplificação')
    ax.set_ylabel('Frequência')
    ax.set_title(f'Q6.2 — Amplificação para {nome}')
    ax.legend()
    print(f"  {nome}: amplif. máx = {amps.max():.2e}  |  κ(A) = {kap:.2e}")

# Q6.3 — Bem vs mal condicionada
print("\n--- Q6.3: Perturbação em A ---")
np.random.seed(3)
A_bem = np.diag([1.0, 1.1, 0.9, 1.05, 0.95])
A_mal_c = hilbert(5)
nivel_A = 1e-6

for mat, nome in [(A_bem, "Bem cond. (diag≈1)"), (A_mal_c, "Mal cond. (H₅)")]:
    b_t = mat @ np.ones(5)
    x_ref = np.linalg.solve(mat, b_t)
    kap = np.linalg.cond(mat)
    erros_A = []
    for _ in range(100):
        dA = nivel_A * np.random.randn(5, 5)
        x_p = np.linalg.solve(mat + dA, b_t)
        erros_A.append(np.linalg.norm(x_p - x_ref) / np.linalg.norm(x_ref))
    print(f"  {nome}: κ={kap:.2e}, erro médio={np.mean(erros_A):.2e}, "
          f"erro máx={np.max(erros_A):.2e}")
print("Implicação: sistemas mal-condicionados são sensíveis a erros de medição,")
print("truncamento e arredondamento — perigosos em aplicações de engenharia.")

# ==============================================================
# SEÇÃO 7 — Projeto Integrador: PageRank
# ==============================================================
print(sep + "SEÇÃO 7 — Projeto Integrador: PageRank Numérico" + sep)

# Q7.1 — Mini-rede 4 páginas
print("--- Q7.1: PageRank da mini-rede (4 páginas) ---")
# Grafo: G[i,j]=1 se j → i
G4 = np.array([[0, 1, 1, 0],
               [0, 0, 1, 1],
               [1, 0, 0, 1],
               [0, 0, 1, 0]], dtype=float)

pi_gauss = pagerank_gauss(G4)
pi_lu    = pagerank_lu(G4)
print(f"PageRank (Gauss): {pi_gauss}")
print(f"PageRank (LU):    {pi_lu}")
print(f"||π||₁ (Gauss) = {pi_gauss.sum():.6f}  (deve ser 1)")
print(f"||π||₁ (LU)    = {pi_lu.sum():.6f}  (deve ser 1)")
ordem = np.argsort(pi_gauss)[::-1] + 1
print(f"Ranking de páginas (decrescente): {ordem.tolist()}")

# Q7.2 — Rede aleatória n=20
print("\n--- Q7.2: PageRank — rede aleatória n=20 ---")
np.random.seed(0)
n20 = 20
G20 = (np.random.rand(n20, n20) < 0.3).astype(float)
np.fill_diagonal(G20, 0)

t0 = time.perf_counter()
pi20_gauss = pagerank_gauss(G20)
t_pr_gauss = time.perf_counter() - t0

t0 = time.perf_counter()
pi20_lu = pagerank_lu(G20)
t_pr_lu = time.perf_counter() - t0

res_gauss = np.linalg.norm(pi20_gauss - pi20_lu)
print(f"Tempo Gauss: {t_pr_gauss*1000:.3f} ms | Tempo LU (scipy): {t_pr_lu*1000:.3f} ms")
print(f"Diferença entre soluções: {res_gauss:.2e}")
print(f"Top 5 páginas (Gauss): {(np.argsort(pi20_gauss)[::-1][:5]+1).tolist()}")

# Q7.3 — Condicionamento × alpha
print("\n--- Q7.3: κ₂(I - α·Pᵀ) vs α ---")
np.random.seed(0)
P4 = construir_matriz_transicao(G4)
alphas = [0.5, 0.7, 0.85, 0.95, 0.99]
kappas_alpha = []
for al in alphas:
    M = np.eye(4) - al * P4.T
    kappas_alpha.append(np.linalg.cond(M))
    print(f"  α={al:.2f}  →  κ = {kappas_alpha[-1]:.2e}")

fig6, ax6 = plt.subplots(figsize=(6, 4))
ax6.semilogy(alphas, kappas_alpha, 'o-b')
ax6.set_xlabel('α (fator de amortecimento)')
ax6.set_ylabel('κ₂(I − α·Pᵀ)')
ax6.set_title('Q7.3 — Condicionamento do sistema PageRank vs α')
ax6.grid(True, ls='--', alpha=0.5)
print("Conclusão: α=0.85 equilibra convergência rápida (α grande) e boa")
print("estabilidade numérica (κ pequeno). α→1 torna o sistema mal-condicionado.")

# ==============================================================
# Salva todas as figuras
# ==============================================================
figs = [fig1, fig2, fig3, fig4, fig5, fig6]
titulos = ["Q1.4_pivoteamento", "Q3.2_cholesky_lu",
           "Q4.2_thomas_gauss", "Q5.1_lei_escala",
           "Q6.2_amplificacao", "Q7.3_pagerank_alpha"]

import os
from matplotlib.backends.backend_pdf import PdfPages

# Salva na mesma pasta onde o script está sendo executado
pasta = os.path.dirname(os.path.abspath(__file__))

with PdfPages(os.path.join(pasta, "resultados.pdf")) as pdf:
    for fig in figs:
        pdf.savefig(fig, bbox_inches='tight')

for i, fig in enumerate(figs):
    fig.savefig(os.path.join(pasta, f"{titulos[i]}.png"), dpi=120, bbox_inches='tight')

print(sep + "Concluído! Todas as figuras salvas em resultados.pdf e .png individuais.")
print(f"Arquivos salvos em: {pasta}")
