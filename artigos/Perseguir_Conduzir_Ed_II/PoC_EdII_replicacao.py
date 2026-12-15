"""
Perseguir ou Conduzir — Edição II
Script de replicação dos resultados dos Apêndices A e B e das Figuras 1 a 3.

Entrada: PoC_EdII_series_mensais.csv e PoC_EdII_funcao_reacao_trimestral.csv
(separador ';', decimal ','), no mesmo diretório deste script.
Séries extraídas em 14 de dezembro de 2026 (BCB, Banco Central de Chile, Banco de la República).
Requisitos: Python 3, numpy, pandas, scipy.

Uso: python PoC_EdII_replicacao.py
"""
import numpy as np
import pandas as pd
from scipy import stats

rng_seed = 0
JANELAS = {"Brasil": ("2000-01", "br_ipca_12m", "br_ipca_mensal", "br_selic_meta"),
           "Chile": ("2001-09", "cl_ipc_12m", "cl_ipc_mensal", "cl_tpm"),
           "Colômbia": ("2000-01", "co_ipc_12m", "co_ipc_mensal", "co_tasa")}


# ---------- utilidades econométricas ----------
def ols(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def adf(y, maxlag=None, const=True):
    """ADF com defasagens escolhidas por AIC até 12*(n/100)^(1/4). Retorna (estatística t, defasagens)."""
    y = np.asarray(y, float); n = len(y)
    if maxlag is None:
        maxlag = int(12 * (n / 100) ** 0.25)
    dy = np.diff(y); best = None
    for L in range(maxlag + 1):
        Y = dy[maxlag:]
        cols = [y[maxlag:-1]] + [dy[maxlag - j:-j] for j in range(1, L + 1)]
        X = np.column_stack(cols + ([np.ones(len(Y))] if const else []))
        b, e = ols(Y, X); k = X.shape[1]
        aic = len(Y) * np.log(e @ e / len(Y)) + 2 * k
        if best is None or aic < best[0]:
            s2 = e @ e / (len(Y) - k)
            se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
            best = (aic, b[0] / se, L)
    return best[1], best[2]


def granger(y, x, p):
    """p-valor (teste F) de que x precede y no sentido de Granger, com p defasagens."""
    y = np.asarray(y, float); x = np.asarray(x, float); n = len(y)
    Y = y[p:]
    ly = [y[p - j:n - j] for j in range(1, p + 1)]
    lx = [x[p - j:n - j] for j in range(1, p + 1)]
    Xr = np.column_stack(ly + [np.ones(len(Y))]); Xu = np.column_stack(ly + lx + [np.ones(len(Y))])
    _, er = ols(Y, Xr); _, eu = ols(Y, Xu); df2 = len(Y) - Xu.shape[1]
    F = ((er @ er - eu @ eu) / p) / (eu @ eu / df2)
    return 1 - stats.f.cdf(F, p, df2)


def engle_granger(y, x):
    """Estatística t do ADF (sem constante) nos resíduos da regressão de nível. Crítico a 5%: -3,34."""
    X = np.column_stack([np.asarray(x, float), np.ones(len(x))])
    _, e = ols(np.asarray(y, float), X)
    return adf(e, const=False)[0]


def xcorr(i, p, K=18):
    """corr(juro_t, inflação_{t+k}); k < 0: a inflação vem antes do juro."""
    df = pd.concat([i, p], axis=1).dropna(); i, p = df.iloc[:, 0], df.iloc[:, 1]
    return {k: i.corr(p.shift(-k)) for k in range(-K, K + 1)}


def plato(c, tol=0.01):
    m = max(c.values()); return [k for k in c if c[k] >= m - tol]


def dessaz(x):
    return x - x.groupby(x.index.month).transform("mean")


# ---------- VAR, resposta a impulso e bootstrap ----------
def var_fit(Y, p):
    T = len(Y)
    X = np.column_stack([np.ones(T - p)] + [Y[p - j:T - j] for j in range(1, p + 1)])
    B = np.linalg.lstsq(X, Y[p:], rcond=None)[0]
    return B, Y[p:] - X @ B


def irf(B, E, p, H=18, k=2):
    """Resposta da inflação (variável 0) a choque de 1 p.p. no juro (variável 1), Cholesky com inflação primeiro."""
    S = E.T @ E / (len(E) - B.shape[0]); P = np.linalg.cholesky(S)
    A = [B[1 + j * k:1 + (j + 1) * k].T for j in range(p)]
    Ph = [np.eye(k)]
    for h in range(1, H + 1):
        Ph.append(sum(A[j] @ Ph[h - 1 - j] for j in range(min(p, h))))
    return np.array([(Ph[h] @ P)[0, 1] for h in range(H + 1)]) / P[1, 1]


def bootstrap_irf(Y, p=12, R=300, H=18, seed=rng_seed):
    rng = np.random.default_rng(seed); B, E = var_fit(Y, p); base = irf(B, E, p, H); out = []
    for _ in range(R):
        e = E[rng.integers(0, len(E), len(E))]; Yb = Y[:p].tolist()
        for t in range(len(E)):
            x = np.concatenate([[1]] + [np.array(Yb[-j]) for j in range(1, p + 1)]); Yb.append(x @ B + e[t])
        Bb, Eb = var_fit(np.array(Yb), p); out.append(irf(Bb, Eb, p, H))
    out = np.array(out)
    return base, np.percentile(out, 5, axis=0), np.percentile(out, 95, axis=0)


def estabilidade(Y, p=12, k=2):
    B, _ = var_fit(Y, p); A = [B[1 + j * k:1 + (j + 1) * k].T for j in range(p)]
    C = np.zeros((k * p, k * p)); C[:k, :] = np.hstack(A); C[k:, :-k] = np.eye(k * (p - 1))
    return max(abs(np.linalg.eigvals(C)))


# ---------- resíduo da função de reação ----------
def nw_se(X, e, L):
    XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, L + 1):
        w = 1 - l / (L + 1); G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += w * (G + G.T)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


def residuo_teste(p, r, horizontes=(3, 6, 9, 12, 18)):
    """i(t) = c + fi*pi(t) + rho*i(t-1); resíduo -> variação da inflação h meses à frente (Newey-West, h+1 defasagens)."""
    df = pd.concat([p, r], axis=1).dropna(); p, r = df.iloc[:, 0], df.iloc[:, 1]
    X = np.column_stack([np.ones(len(df) - 1), p.values[1:], r.values[:-1]]); y = r.values[1:]
    b, u = ols(y, X); u = pd.Series(u, index=df.index[1:]); res = {}
    for h in horizontes:
        dd = pd.concat([p.shift(-h) - p, u], axis=1).dropna()
        xx = np.column_stack([np.ones(len(dd)), dd.iloc[:, 1].values]); bb, e = ols(dd.iloc[:, 0].values, xx)
        res[h] = (bb[1], nw_se(xx, e, h + 1)[1])
    return b, res


# ---------- execução ----------
if __name__ == "__main__":
    M = pd.read_csv("PoC_EdII_series_mensais.csv", sep=";", decimal=",")
    M.index = pd.PeriodIndex(M.pop("mes"), freq="M")
    for pais, (ini, c12, cm, cj) in JANELAS.items():
        d = M[[c12, cm, cj]].loc[ini:].dropna(); p12, pm, i = d[c12], d[cm], d[cj]
        c = xcorr(i, p12); cd = xcorr(i.diff(), p12.diff()); cmen = xcorr(i.diff(), dessaz(pm), 6)
        print(f"\n=== {pais} ({d.index[0]} a {d.index[-1]}, n = {len(d)}) ===")
        print(f"correlação em nível {p12.corr(i):+.2f} | em diferenças {p12.diff().corr(i.diff()):+.2f}")
        print(f"platô cross-corr (nível) {plato(c)} | pico em diferenças {max(cd, key=cd.get)}"
              f" | inflação mensal x variação do juro: pico {max(cmen, key=cmen.get)}")
        print(f"ADF inflação {adf(p12)[0]:.2f} | ADF juro {adf(i)[0]:.2f} | Engle-Granger {engle_granger(p12, i):.2f}")
        for L in (6, 12):
            print(f"Granger ({L} def.): juro->inflação p = {granger(p12, i, L):.3f}; inflação->juro p = {granger(i, p12, L):.3f}")
        Y = d[[c12, cj]].values
        base, lo, hi = bootstrap_irf(Y)
        sig = [h for h in range(19) if lo[h] > 0]
        print(f"VAR(12) estável: maior autovalor {estabilidade(Y):.3f} | resposta acima de zero (banda 90%) nos meses {sig}")
        _, res = residuo_teste(p12, i)
        print("resíduo -> inflação futura:", {h: f"{v[0]:+.2f} ({v[1]:.2f})" for h, v in res.items()})

    # Função de reação trimestral do Brasil (4T20 a 2T26)
    Q = pd.read_csv("PoC_EdII_funcao_reacao_trimestral.csv", sep=";", decimal=",")
    y = Q["selic_meta_fim"].values
    for col, nome in (("hiato_tempo_real", "hiato em tempo real"), ("hiato_revisado", "hiato revisado")):
        X = np.column_stack([np.ones(len(Q)), Q["selic_meta_anterior"], Q["focus_ipca12_fim"] - Q["meta_12m_ponderada"], Q[col]])
        b, e = ols(y, X); n, k = X.shape
        XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
        se = np.sqrt(np.diag(XtXi @ S @ XtXi) * n / (n - k))
        print(f"\nFunção de reação ({nome}): c {b[0]:.2f} ({se[0]:.2f}) rho {b[1]:.2f} ({se[1]:.2f}) "
              f"fi {b[2]:.2f} ({se[2]:.2f}) gama {b[3]:.2f} ({se[3]:.2f})")
