"""Revisión JPC — C2: umbrales DERIVADOS del problema de decisión secuencial (Revisor 4, punto 1; R1.2).

En lugar de elegir (d_L, d_U) por búsqueda en malla con los costos de entrenamiento, la decisión en cada
bloque se obtiene resolviendo el problema secuencial por programación dinámica (inducción hacia atrás):

    V_n(l) = min{ costo de intervenir(p),  costo de reentrenar(p),
                  costo de esperar un bloque(p) + E[ V_{n+1}(l + a * dB_{n+1}) | l ] },   p = 1/(1+e^{-l})

  l       log-odds posterior de falla (calibrado: l = logit pi0_A + a * log BF_n + c * omega * l_S)
  a, c    escalas de la recalibración del factor de Bayes (12_calibracion_bf.py), estimadas en entrenamiento
  dB_n    incremento del log BF en el bloque n; su distribución bajo cada hipótesis se toma de las
          trayectorias REALES de TEP-entrenamiento (no del modelo gaussiano), y se mezcla con p
  costos  los mismos de la función de costo realizado (sección 6): C_I, C_M = C_I + kappa C_FA,
          C_FA + C_R, C_R; esperar cuesta eta c_F si es falla y c_D si es cambio legítimo
  n_max   decisión forzada: min(intervenir, reentrenar)

La solución da regiones de decisión que dependen de n (umbrales variables en el tiempo) y que NO dependen
de pi0: la tasa base solo fija el punto de partida l_0. Por eso no hay que reajustar nada por celda.

Compara, en TEP-prueba y en el 3W (con todas las referencias y con monitor común):
  BRP-T / BRP-TS con umbrales de malla (V4)                    -> P6, P7
  BRP-T / BRP-TS con umbrales derivados y evidencia calibrada  -> P6-PD, P7-PD
  BRP-T / BRP-TS con umbrales derivados SIN calibrar (a=c=1)   -> P6-PD-nc, P7-PD-nc (muestra por qué
                                                                  hace falta la calibración)
y repite la comparación con eta = 0.5 y 0.25, donde los umbrales derivados se recalculan sin datos.

Escribe en 03_resultados/05_revision/c2_umbrales/.

Uso:
    python 02_scripts/13_c2_umbrales_dp.py
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brp  # noqa: E402
import revision_comun as rc  # noqa: E402

cal = importlib.import_module("12_calibracion_bf")

GRILLA_L = np.linspace(-20, 20, 1601)     # log-odds posterior


# ==============================================================================
# Incrementos empíricos del log BF por hipótesis y bloque
# ==============================================================================
def incrementos(ctx: rc.Contexto, n_max: int) -> dict:
    """{(clase, n): (dB, pesos)} con dB_n = logBF_n - logBF_{n-1} (logBF_0 = 0) en TEP-entrenamiento.
    Cada subtipo pesa lo mismo dentro de su clase, como en el costo J."""
    E = ctx.E.iloc[:ctx.n_base]
    ent = ctx.ent[:ctx.n_base] & (E.tau0 >= 0).to_numpy()
    LB = ctx.lbf[:ctx.n_base][ent]
    cl = E.clase[ent].to_numpy()
    st = E.subtipo[ent].to_numpy()
    out = {}
    for c in ("falla", "deriva"):
        mk = cl == c
        subs = np.unique(st[mk])
        w_ep = np.zeros(mk.sum())
        for s in subs:
            w_ep[st[mk] == s] = 1.0 / len(subs) / (st[mk] == s).sum()
        B = LB[mk]
        prev = np.zeros(len(B))
        for n in range(1, n_max + 1):
            cur = B[:, n - 1]
            ok = ~np.isnan(cur)
            d = cur[ok] - prev[ok]
            w = w_ep[ok] / w_ep[ok].sum()
            out[(c, n)] = (d, w)
            prev = np.where(ok, cur, prev)
    return out


def resolver(kappa: float, eta: float, a: float, inc: dict, n_max: int) -> list[np.ndarray]:
    """Devuelve, para n = 0..n_max, la acción óptima en cada punto de GRILLA_L: 1 = I, 0 = R, -1 = esperar."""
    C_M = rc.C_I + kappa * rc.C_FA
    c_F = C_M / rc.T_M_BLOQUES
    p = 1 / (1 + np.exp(-GRILLA_L))
    cI = p * rc.C_I + (1 - p) * (rc.C_FA + rc.C_R)
    cR = p * C_M + (1 - p) * rc.C_R
    espera = p * eta * c_F + (1 - p) * rc.C_D_BLOQUE
    V = np.minimum(cI, cR)
    acciones = [None] * (n_max + 1)
    acciones[n_max] = np.where(cI < cR, 1, 0)
    for n in range(n_max - 1, -1, -1):
        dF, wF = inc[("falla", n + 1)]
        dD, wD = inc[("deriva", n + 1)]
        L = GRILLA_L[:, None]
        EF = (np.interp(L + a * dF[None, :], GRILLA_L, V) * wF[None, :]).sum(1)
        ED = (np.interp(L + a * dD[None, :], GRILLA_L, V) * wD[None, :]).sum(1)
        cW = espera + p * EF + (1 - p) * ED
        Vn = np.minimum(np.minimum(cI, cR), cW)
        acc = np.where(cW < np.minimum(cI, cR), -1, np.where(cI < cR, 1, 0))
        acciones[n] = acc
        V = Vn
    return acciones


def umbrales_de(acciones: list[np.ndarray], kappa: float) -> pd.DataFrame:
    """Umbrales equivalentes en log-odds relativos a logit p*: d_U(n) y d_L(n)."""
    lps = float(brp.logit(1 / (1 + kappa)))
    filas = []
    for n, acc in enumerate(acciones):
        I_ = GRILLA_L[acc == 1]
        R_ = GRILLA_L[acc == 0]
        filas.append(dict(kappa=kappa, n=n, d_U=float(I_.min() - lps) if I_.size else np.inf,
                          d_L=float(lps - R_.max()) if R_.size else np.inf))
    return pd.DataFrame(filas)


def decidir_pd(l0: np.ndarray, LBF: np.ndarray, a: float, acciones: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Aplica la política derivada a cada episodio (vectorizado). l_n = l0 + a * logBF_n; en el último
    bloque disponible, si la política dice esperar, se toma la decisión forzada (min de I y R)."""
    E, n_max = LBF.shape
    Lm = l0[:, None] + a * np.column_stack([np.zeros(E), LBF])          # (E, n_max + 1)
    hay = ~np.isnan(Lm)
    idx = np.clip(np.searchsorted(GRILLA_L, np.where(hay, Lm, 0.0)), 0, len(GRILLA_L) - 1)
    A = np.full(Lm.shape, -1, dtype=int)
    for n in range(n_max + 1):
        A[:, n] = acciones[n][idx[:, n]]
    ultimo = hay.sum(1) - 1                                               # último índice disponible
    filas = np.arange(E)
    forzada = acciones[n_max][idx[filas, ultimo]]
    A[filas, ultimo] = np.where(A[filas, ultimo] == -1, forzada, A[filas, ultimo])
    A[~hay] = -1
    decide = A != -1
    n_dec = np.argmax(decide, 1)
    accion = A[filas, n_dec]
    return accion, n_dec


def main() -> None:
    t0 = time.time()
    sal = rc.DIR_REVISION / "c2_umbrales"
    sal.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    print("C2: cargando V4_corregida...")
    ctx = rc.cargar("V4_corregida", verbose=False)
    esc = cal.ajustar_escalas(ctx)
    print(f"  escalas de calibración: a(BRP-T) = {esc['a_P6']:.4f}; a(BRP-TS) = {esc['a_P7']:.4f}, "
          f"c(BRP-TS) = {esc['c_P7']:.4f}")
    n_max = ctx.lbf.shape[1]
    inc = incrementos(ctx, n_max)
    E = ctx.E
    tau = E.tau0.to_numpy()
    L = E.L.to_numpy()

    variantes = {"P6-PD": ("P6", esc["a_P6"], 0.0), "P7-PD": ("P7", esc["a_P7"], esc["c_P7"]),
                 "P6-PD-nc": ("P6", 1.0, 0.0), "P7-PD-nc": ("P7", 1.0, 1.0)}
    resultados, umbr = [], []
    for eta in (1.0, 0.5, 0.25):
        for kappa in rc.KAPPAS:
            pols = {}
            for nombre, (q, a, c) in variantes.items():
                acc_pd = resolver(kappa, eta, a, inc, n_max)
                if nombre in ("P6-PD", "P7-PD"):
                    umbr.append(umbrales_de(acc_pd, kappa).assign(eta=eta, politica=nombre))
                pols[nombre] = (acc_pd, a, c * rc.OMEGA[q])
            for pi0 in rc.PI0S:
                prior = ctx.previa(pi0)
                d = {}
                for q in rc.SIMPLES + ["PR"]:
                    g, _ = ctx.ajustar_fija(q, kappa, pi0)
                    g = g.copy()
                    g["costo"] = rc.costos(g, kappa, eta)
                    d[q] = g
                for q in rc.OMEGA:   # umbrales de malla reajustados para este eta (como en 05)
                    best, Jb = None, np.inf
                    for dL in rc.GRILLA_D:
                        for dU in rc.GRILLA_D:
                            dd = ctx.decisiones_brp(kappa, prior, rc.OMEGA[q], dL, dU)
                            cc = rc.costos(dd, kappa, eta)
                            Jt = rc.costo_medio(dd[ctx.ent], cc[ctx.ent], pi0)
                            if Jt < Jb:
                                best, Jb = dd.assign(costo=cc), Jt
                    d[q] = best
                for nombre, (acc_pd, a, cw) in pols.items():
                    l0 = brp.logit(prior) + cw * ctx.lS
                    accion, n = decidir_pd(l0, ctx.lbf, a, acc_pd)
                    out = E[rc.COLUMNAS_E].copy()
                    out["accion"] = np.where(tau < 0, "ninguna", np.where(accion == 1, "I", "R"))
                    out["t_dec"] = np.where(tau < 0, -1, tau + n * L)
                    out["costo"] = rc.costos(out, kappa, eta)
                    d[nombre] = out
                for q, g in d.items():
                    for cj in ("TEP-test", "3W"):
                        gg = g[g.conjunto == cj]
                        resultados.append(dict(eta=eta, kappa=kappa, pi0=pi0, conjunto=cj, politica=q,
                                               **rc.metricas(gg, gg.costo.to_numpy(), pi0)))
            print(f"    eta = {eta:g}, kappa = {kappa} listo ({time.time() - t0:.0f} s)")
    res = pd.DataFrame(resultados)
    res.to_csv(sal / "c2_resultados_por_celda.csv", index=False)
    pd.concat(umbr).to_csv(sal / "c2_umbrales_derivados.csv", index=False)

    filas = []
    grupos = {"todas": rc.SIMPLES, "monitor_comun": ["P0", "PR", "P4", "P5"]}
    capa = ["P6", "P7", "P6-PD", "P7-PD", "P6-PD-nc", "P7-PD-nc"]
    for eta in (1.0, 0.5, 0.25):
        for grupo, refs in grupos.items():
            for cj in ("TEP-test", "3W"):
                t = res[(res.eta == eta) & (res.conjunto == cj)].pivot_table(index=["kappa", "pi0"], columns="politica",
                                                                              values="J")
                for q in capa:     # cada variante de la capa se compara con las referencias por separado
                    cols = [c for c in refs if c in t.columns] + [q]
                    tt = t[cols]
                    aa = tt.div(tt.min(axis=1), axis=0) - 1
                    filas.append(dict(eta=eta, grupo=grupo, conjunto=cj, politica=q, arrep_max=aa[q].max(),
                                      arrep_medio=aa[q].mean(), celdas_ganadas=int((tt.idxmin(axis=1) == q).sum())))
    rob = pd.DataFrame(filas)
    rob.to_csv(sal / "c2_robustez.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = pd.concat(umbr)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for ax, q in zip(axs, ("P6-PD", "P7-PD")):
        g = u[(u.politica == q) & (u.eta == 1.0) & (u.kappa == 10)]
        ax.step(g.n, g.d_U.clip(upper=10), where="post", color="#e34948", label="$d_U(n)$ (intervene)")
        ax.step(g.n, -g.d_L.clip(upper=10), where="post", color="#2a78d6", label="$-d_L(n)$ (retrain)")
        ax.axhline(0, color="#8a8984", linewidth=0.8)
        ax.set_title(f"{q}, $\\kappa=10$, $\\eta=1$", loc="left", fontsize=8.5)
        ax.set_xlabel("Blocks after the alarm, $n$")
    axs[0].set_ylabel(r"Threshold relative to logit $p^\ast$")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(sal / f"fig_umbrales_derivados.{ext}", dpi=300)
    plt.close(fig)

    print("\nRobustez (peor caso / media / celdas ganadas), cada variante frente a las referencias:")
    print(rob.pivot_table(index=["eta", "grupo", "conjunto", "politica"], values=["arrep_max", "arrep_medio",
                                                                                   "celdas_ganadas"]).round(4).to_string())
    print("\nUmbrales derivados (kappa = 10, eta = 1):")
    print(u[(u.kappa == 10) & (u.eta == 1.0)].round(3).to_string(index=False))
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
