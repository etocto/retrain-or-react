"""Revisión JPC — Recalibración del factor de Bayes (respuesta completa a R1.3).

El PT2 mostró que p_n está bien calibrada en la alarma pero no después de varios bloques: el factor
de Bayes se vuelve demasiado extremo porque el modelo simplifica la realidad. Aquí se estima, SOLO con
los episodios de TEP-entrenamiento, una recalibración de temperatura:

    logit p_n = logit pi0_A + a * log BF_n + c * omega * l_S

  a  escala de la evidencia temporal (a < 1: el factor de Bayes era demasiado extremo)
  c  escala de la evidencia espacial (solo BRP-TS)

a y c se estiman por máxima verosimilitud logística con pesos que equilibran las clases (así no
dependen de pi0) y con todos los bloques n = 1..20 de cada alarma. Después se repite todo con la
evidencia recalibrada (umbrales reajustados en cada celda) y se compara con V4:
  - calibración en TEP-prueba (Brier, ECE, banda alrededor de p*)
  - robustez en las 35 celdas (TEP-prueba, 3W y monitor común)

Escribe en 03_resultados/05_revision/calibracion_bf/.

Uso:
    python 02_scripts/12_calibracion_bf.py
"""
from __future__ import annotations

import copy
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brp  # noqa: E402
import revision_comun as rc  # noqa: E402

an = importlib.import_module("08_pt2_analisis")


def ajustar_escalas(ctx: rc.Contexto) -> dict:
    E = ctx.E.iloc[:ctx.n_base]
    ent = ctx.ent[:ctx.n_base] & (E.tau0 >= 0).to_numpy()
    LB = ctx.lbf[:ctx.n_base][ent]
    lS = ctx.lS[:ctx.n_base][ent]
    y_ep = (E.clase[ent] == "falla").to_numpy().astype(float)
    # pesos: cada clase pesa 1/2 y cada subtipo pesa lo mismo dentro de su clase; cada alarma reparte su
    # peso entre sus bloques disponibles (así una trayectoria larga no pesa más que una corta)
    w_ep = np.zeros(ent.sum())
    sub = E.subtipo[ent].to_numpy()
    for cl in (0.0, 1.0):
        mk = y_ep == cl
        subs = np.unique(sub[mk])
        for st in subs:
            ms = mk & (sub == st)
            w_ep[ms] = 0.5 / len(subs) / ms.sum()
    filas_x, filas_s, filas_y, filas_w = [], [], [], []
    for k in range(len(LB)):
        ok = ~np.isnan(LB[k])
        if not ok.any():
            continue
        filas_x.append(LB[k][ok])
        filas_s.append(np.full(ok.sum(), lS[k]))
        filas_y.append(np.full(ok.sum(), y_ep[k]))
        filas_w.append(np.full(ok.sum(), w_ep[k] / ok.sum()))
    x, s, y, w = (np.concatenate(v) for v in (filas_x, filas_s, filas_y, filas_w))

    def nll(par, usar_s):
        a = par[0]
        c = par[1] if usar_s else 0.0
        z = a * x + c * s
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)))

    rA = optimize.minimize(nll, [1.0], args=(False,), method="Nelder-Mead")
    rAC = optimize.minimize(nll, [1.0, 1.0], args=(True,), method="Nelder-Mead")
    return dict(a_P6=float(rA.x[0]), a_P7=float(rAC.x[0]), c_P7=float(rAC.x[1]),
                nll_sin=float(nll([1.0], False)), nll_P6=float(rA.fun),
                nll_sin_S=float(nll([1.0, 1.0], True)), nll_P7=float(rAC.fun))


def costos_por_celda(ctx: rc.Contexto, politicas: list[str]) -> pd.DataFrame:
    filas = []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            for q in politicas:
                d = ctx.ajustar_brp(q, kappa, pi0)[0] if q in rc.OMEGA else ctx.ajustar_fija(q, kappa, pi0)[0]
                for cj in ("TEP-test", "3W"):
                    g = d[d.conjunto == cj]
                    filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=q,
                                      J=rc.costo_medio(g, g.costo.to_numpy(), pi0)))
    return pd.DataFrame(filas)


def robustez(tabla: pd.DataFrame, etiqueta: str) -> pd.DataFrame:
    filas = []
    for grupo, pols in (("todas", rc.POLITICAS), ("monitor_comun", ["P0", "PR", "P4", "P5", "P6", "P7"])):
        t = tabla[tabla.politica.isin(pols)].pivot_table(index=["conjunto", "kappa", "pi0"], columns="politica",
                                                          values="J")
        a = t.div(t.min(axis=1), axis=0) - 1
        for cj in ("TEP-test", "3W"):
            ac, tc = a.loc[cj], t.loc[cj]
            gan = tc.idxmin(axis=1).value_counts()
            for q in pols:
                filas.append(dict(version=etiqueta, grupo=grupo, conjunto=cj, politica=q, arrep_max=ac[q].max(),
                                  arrep_medio=ac[q].mean(), celdas_ganadas=int(gan.get(q, 0))))
    return pd.DataFrame(filas)


def main() -> None:
    t0 = time.time()
    sal = rc.DIR_REVISION / "calibracion_bf"
    sal.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    print("Cargando V4_corregida...")
    ctx = rc.cargar("V4_corregida", verbose=False)
    esc = ajustar_escalas(ctx)
    pd.DataFrame([esc]).to_csv(sal / "escalas_estimadas.csv", index=False)
    print(f"Escalas estimadas en TEP-entrenamiento: a(BRP-T) = {esc['a_P6']:.4f}; "
          f"a(BRP-TS) = {esc['a_P7']:.4f}, c(BRP-TS) = {esc['c_P7']:.4f}")

    # Contexto recalibrado: BRP-T y BRP-TS comparten la misma evidencia en ctx, así que se crean dos
    # contextos (uno con la escala de BRP-T y otro con la de BRP-TS) y se toma P6 del primero y P7 del segundo.
    def escalado(a, c):
        nuevo = copy.copy(ctx)
        nuevo.LBF = {k: v * a for k, v in ctx.LBF.items()}
        nuevo.lS = ctx.lS * c
        nuevo._cache = {}
        return nuevo
    ctx6, ctx7 = escalado(esc["a_P6"], 1.0), escalado(esc["a_P7"], esc["c_P7"])

    # Calibración en prueba (misma función del PT2; las filas "V4_corregida" son las que importan)
    carpetas = {n: sal / n for n in ("sin_recalibrar", "recal_BRP_T", "recal_BRP_TS")}
    for c_ in carpetas.values():
        c_.mkdir(exist_ok=True)
    cal0 = an.parte_calibracion(ctx, carpetas["sin_recalibrar"])
    cal6 = an.parte_calibracion(ctx6, carpetas["recal_BRP_T"])
    cal7 = an.parte_calibracion(ctx7, carpetas["recal_BRP_TS"])
    cal = pd.concat([cal0[cal0.version == "V4_corregida"].assign(evidencia="V4 sin recalibrar"),
                     cal6[(cal6.version == "V4_corregida") & (cal6.politica == "P6")].assign(evidencia="recalibrada"),
                     cal7[(cal7.version == "V4_corregida") & (cal7.politica == "P7")].assign(evidencia="recalibrada")])
    cal.to_csv(sal / "calibracion_comparada.csv", index=False)
    print(f"Calibración lista ({time.time() - t0:.0f} s)")

    # Robustez: las referencias y la V4 de ctx; P6 recalibrado de ctx6 y P7 recalibrado de ctx7
    base = costos_por_celda(ctx, rc.POLITICAS + ["PR"])
    t6 = costos_por_celda(ctx6, ["P6"])
    t7 = costos_por_celda(ctx7, ["P7"])
    recal = pd.concat([base[~base.politica.isin(["P6", "P7"])], t6, t7])
    rob = pd.concat([robustez(base, "V4 sin recalibrar"), robustez(recal, "recalibrada")])
    rob.to_csv(sal / "robustez_comparada.csv", index=False)
    print(f"Robustez lista ({time.time() - t0:.0f} s)")

    print("\nCalibración en TEP-prueba (pi0 = 0.2): Brier y ECE por número de bloques")
    c = cal[(cal.pi0 == 0.2)]
    print(c.pivot_table(index=["politica", "n"], columns="evidencia", values=["brier", "ece"]).round(4).to_string())
    print("\nBanda alrededor de p* (kappa = 10): probabilidad predicha frente a frecuencia observada")
    print(c[["evidencia", "politica", "n", "banda_pstar_k10_pred", "banda_pstar_k10_obs", "banda_pstar_k10_peso"]]
          .round(3).to_string(index=False))
    print("\nRobustez (peor caso / media / celdas ganadas):")
    print(rob[rob.politica.isin(["P5", "P6", "P7"])].pivot_table(index=["grupo", "conjunto", "politica"],
          columns="version", values=["arrep_max", "arrep_medio", "celdas_ganadas"]).round(4).to_string())
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
