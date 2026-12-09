"""Revisión JPC — PT1: correcciones metodológicas del Revisor 1 y su efecto en los resultados.

Corre la evaluación de 05_evaluar.py (mismas celdas kappa x pi0, misma calibración en
TEP-entrenamiento, misma evaluación en TEP-prueba, 3W y 3W recalibrado) en cinco versiones:

  V0_original   la versión enviada (debe reproducir 03_resultados/03_evaluacion/robustez.csv)
  V1_empate     solo la regla de empate de la Proposición 1 (R1.2)
  V2_previa     solo la previa en la alarma pi0_A en lugar de pi0 (R1.4)
  V3_z1         solo el factor de Bayes condicional en z_1 (R1.3)
  V4_corregida  las tres correcciones juntas (candidata a versión principal)

Las políticas P0-P5 no dependen de estas correcciones y se calculan una sola vez.
El costo J sigue ponderando con pi0 (proporción de fallas entre los episodios de cambio):
lo único que cambia en V2 y V4 es la previa que usa el BRP en el instante de la alarma.

No modifica ningún archivo existente. Lee 03_resultados/02_politicas/ (salida de 04) y
escribe en 03_resultados/05_revision/pt1/.

Uso (desde la carpeta raíz del proyecto, en la terminal de VS Code):
    python 02_scripts/07_pt1_correcciones.py
    python 02_scripts/07_pt1_correcciones.py --versiones V0_original V4_corregida   # solo algunas
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brp  # noqa: E402
import brp_v2  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
DIR_ENT = RAIZ / "03_resultados" / "02_politicas"
DIR_PUBLICADO = RAIZ / "03_resultados" / "03_evaluacion"
DIR_SAL = RAIZ / "03_resultados" / "05_revision" / "pt1"

# --- Mismos parámetros que 05_evaluar.py (no cambiar: se comparan con lo publicado) ---
C_FA, C_I, C_R = 1.0, 1.0, 0.2
T_M_BLOQUES = 50
C_D_BLOQUE = 0.01
ETA_BASE = 1.0
KAPPAS = (1, 2, 5, 10, 20, 50, 100)
PI0S = (0.05, 0.1, 0.2, 0.3, 0.5)
KAPPA_BASE, PI0_BASE = 10, 0.2
KAPPA_SENS, PI0_SENS = 10, 0.1
N_MIN_BLOQUES = 3
GRILLA_D = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, np.inf)
OMEGA = {"P6": 0.0, "P7": 1.0}
LIMITE_LS = 5.0
PERIODO_H = {"TEP": 0.05, "3W": 1 / 60}
COLUMNAS_E = ["id", "fuente", "clase", "subtipo", "conjunto", "inicio", "tau0", "L", "T"]
POLITICAS = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"]
SIMPLES = POLITICAS[:6]
CONJUNTOS = ["TEP-train", "TEP-val", "TEP-test", "3W", "3W-recal"]

VERSIONES = {  # nombre: (z1 condicional, previa en la alarma, empate estricto)
    "V0_original": (False, False, False),
    "V1_empate": (False, False, True),
    "V2_previa": (False, True, False),
    "V3_z1": (True, False, False),
    "V4_corregida": (True, True, True),
}


# ==============================================================================
# Costos y métricas (copiados de 05_evaluar.py sin cambios)
# ==============================================================================
def costos(d: pd.DataFrame, kappa: float, eta: float = ETA_BASE) -> np.ndarray:
    C_M = C_I + kappa * C_FA
    c_F = C_M / T_M_BLOQUES
    acc = d["accion"].to_numpy()
    t_dec = d["t_dec"].to_numpy(float)
    ini, tau, L, T = (d[c].to_numpy(float) for c in ("inicio", "tau0", "L", "T"))
    decidio = acc != "ninguna"
    falla = d["clase"].to_numpy() == "falla"
    t_fin = np.where(decidio, t_dec, T)
    t_senal = np.where((tau >= 0) & (tau < t_fin), tau, t_fin)
    d_oculta = np.clip(t_senal - ini, 0, None) / L
    d_diag = np.clip(t_fin - t_senal, 0, None) / L
    c_falla = c_F * (d_oculta + eta * d_diag) + np.where(acc == "I", C_I, C_M)
    w = np.where(decidio & (tau >= 0), np.clip(t_dec - tau, 0, None), 0) / L
    c_deriva = np.select([acc == "I", acc == "R"], [C_FA + C_R + C_D_BLOQUE * w, C_R + C_D_BLOQUE * w], 0.0)
    return np.where(falla, c_falla, c_deriva)


def costo_medio(d: pd.DataFrame, c: np.ndarray, pi0: float) -> float:
    t = pd.DataFrame(dict(clase=d["clase"].to_numpy(), subtipo=d["subtipo"].to_numpy(), c=c))
    m = t.groupby(["clase", "subtipo"]).c.mean().groupby(level=0).mean()
    return pi0 * float(m.get("falla", np.nan)) + (1 - pi0) * float(m.get("deriva", np.nan))


def metricas(d: pd.DataFrame, c: np.ndarray, pi0: float) -> dict:
    per = d["fuente"].map(PERIODO_H).to_numpy(float)
    f = (d["clase"] == "falla").to_numpy()
    acc = d["accion"].to_numpy()
    t = d["t_dec"].to_numpy(float)
    ret = (t - d["inicio"].to_numpy(float)) * per
    fI = f & (acc == "I")
    return dict(J=costo_medio(d, c, pi0),
                enmascaramiento=float(np.mean(acc[f] == "R")) if f.any() else np.nan,
                no_detectada=float(np.mean(acc[f] == "ninguna")) if f.any() else np.nan,
                interv_falsa=float(np.mean(acc[~f] == "I")) if (~f).any() else np.nan,
                retardo_h=float(np.median(ret[fI])) if fI.any() else np.nan)


def _auc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)))


def decisiones_fijas(reg: pd.DataFrame, E: pd.DataFrame, umbrales_S: np.ndarray) -> pd.DataFrame:
    base = reg[["id", "politica", "valor", "accion", "t_decision"]].rename(columns={"t_decision": "t_dec"})
    base["config"] = base["valor"].map(lambda v: "-" if pd.isna(v) else f"{v:g}")
    filas = [base.drop(columns="valor")]
    S, tau = E["S"].to_numpy(), E["tau0"].to_numpy()
    for s in umbrales_S:
        acc = np.where(tau < 0, "ninguna", np.where(S > s, "R", "I"))
        filas.append(pd.DataFrame(dict(id=E["id"], politica="P5", config=f"{s:.3f}", accion=acc, t_dec=tau)))
    return pd.concat(filas, ignore_index=True)


# ==============================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--versiones", nargs="+", default=list(VERSIONES), choices=list(VERSIONES))
    p.add_argument("--salida", type=Path, default=DIR_SAL)
    args = p.parse_args()
    t0 = time.time()
    sal = args.salida
    sal.mkdir(parents=True, exist_ok=True)

    import joblib
    meta = pd.read_csv(DIR_ENT / "episodios_meta.csv")
    reg = pd.read_csv(DIR_ENT / "registros_politicas.csv")
    tray = joblib.load(DIR_ENT / "trayectorias.joblib")

    E = meta[meta.clase != "normal"].reset_index(drop=True)
    E["conjunto"] = np.where(E.fuente == "3W", "3W", "TEP-" + E.particion.astype(str))
    ent0 = (E.conjunto == "TEP-train").to_numpy()

    # --- Calibración de la evidencia (idéntica a 05) ---------------------------------
    rho = meta.groupby("fuente").rho_bloques.median().clip(0, 0.9).fillna(0).to_dict()
    zs = [np.asarray(tray[i]["z"], float) for i in E.id]
    zF = [z for z, e, c in zip(zs, ent0, E.clase) if e and c == "falla"]
    zD = [z for z, e, c in zip(zs, ent0, E.clase) if e and c == "deriva"]
    previas = brp.calibrar_previas(zF, zD, rho=rho.get("TEP", 0.0))
    print("Previas (Bayes empírico, TEP-entrenamiento):", previas)

    n_max = int(E.n_max.max())

    def matrices(filas: pd.DataFrame, condicional: bool, escala: np.ndarray | None = None):
        LBF = np.full((len(filas), n_max), np.nan)
        OK = np.ones((len(filas), n_max), dtype=bool)      # EXIGIR_N_MIN_PARA_DECIDIR = False en 05
        for k, (i, fuente) in enumerate(zip(filas.id, filas.fuente)):
            z = np.asarray(tray[i]["z"], float)
            if len(z) == 0:
                continue
            f = 1.0 if escala is None else float(escala[k])
            pr = brp.replace(previas, rho=rho.get(fuente, 0.0),
                             sigma2_F=previas.sigma2_F * f, sigma2_D=previas.sigma2_D * f)
            fun = brp_v2.trayectoria_log_bf_condicional if condicional else brp.trayectoria_log_bf
            l, _ = fun(z, pr)
            LBF[k, :len(l)] = l
        return LBF

    # Recalibración sin etiquetas del 3W (idéntica a 05)
    s2_tep = brp.escala_residual([np.asarray(tray[i]["z"], float) for i in E.id[ent0]])
    w3 = (E.fuente == "3W").to_numpy()
    E3 = E[w3].copy()
    E3["conjunto"] = "3W-recal"
    escala3 = np.ones(len(E3))
    for k in sorted(E3.pliegue.dropna().unique()):
        otros = E3.id[E3.pliegue != k]
        s2 = brp.escala_residual([np.asarray(tray[i]["z"], float) for i in otros])
        escala3[(E3.pliegue == k).to_numpy()] = s2 / s2_tep

    print("Calculando log BF_n (versión enviada y condicional en z_1)...")
    LBF_por_tipo = {}
    for cond in (False, True):
        if any(VERSIONES[v][0] == cond for v in args.versiones):
            LBF_por_tipo[cond] = np.vstack([matrices(E, cond), matrices(E3, cond, escala3)])
            print(f"  condicional={cond}: listo ({time.time() - t0:.0f} s)")

    # Evidencia espacial (idéntica a 05)
    S = E.S.to_numpy(float)
    okS = ent0 & ~np.isnan(S)
    kdeF = stats.gaussian_kde(S[okS & (E.clase == "falla").to_numpy()])
    kdeD = stats.gaussian_kde(S[okS & (E.clase == "deriva").to_numpy()])
    lS = np.zeros(len(E))
    m = ~np.isnan(S)
    lS[m] = np.clip(np.log(kdeF(S[m]) + 1e-300) - np.log(kdeD(S[m]) + 1e-300), -LIMITE_LS, LIMITE_LS)

    # --- Tasas de detección del monitor estático en entrenamiento (para pi0_A) -------
    # Cada subtipo pesa lo mismo dentro de su clase, igual que en el costo J.
    det = (E[ent0].assign(det=E.tau0[ent0] >= 0).groupby(["clase", "subtipo"]).det.mean()
           .groupby(level=0).mean())
    d_F, d_D = float(det["falla"]), float(det["deriva"])
    print(f"Tasas de detección (TEP-entrenamiento): d_F = {d_F:.4f}, d_D = {d_D:.4f}")

    EE = pd.concat([E, E3], ignore_index=True)
    lS_all = np.concatenate([lS, lS[w3]])
    ent = (EE.conjunto == "TEP-train").to_numpy()
    tau_all = EE.tau0.to_numpy()
    L_all = EE.L.to_numpy()

    # --- P0-P5: una sola vez -------------------------------------------------------
    S0 = S[okS]
    umbrales_S = np.concatenate([[-np.inf], np.unique(np.quantile(S0, np.linspace(0, 1, 21))), [np.inf]])
    dec = decisiones_fijas(reg, E, umbrales_S).merge(EE[COLUMNAS_E], on="id")
    filas_fijas = []
    for kappa in KAPPAS:
        dec["costo"] = costos(dec, kappa)
        for pi0 in PI0S:
            for politica in SIMPLES:
                dp = dec[dec.politica == politica]
                cal = dp[dp.conjunto == "TEP-train"]
                J_cfg = {cf: costo_medio(g, g.costo.to_numpy(), pi0) for cf, g in cal.groupby("config")}
                mejor = min(J_cfg, key=J_cfg.get)
                for cj in CONJUNTOS:
                    g = dp[(dp.config == mejor) & (dp.conjunto == cj)]
                    if len(g):
                        filas_fijas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=politica,
                                                config=mejor, **metricas(g, g.costo.to_numpy(), pi0)))
    fijas = pd.DataFrame(filas_fijas)
    print(f"P0-P5 listos ({time.time() - t0:.0f} s)")

    def decisiones_brp(LBF, pi0_prior, kappa, omega, dL, dU, estricta):
        a, n = brp_v2.decidir(LBF, np.ones_like(LBF, dtype=bool), lS_all, pi0_prior, omega,
                              1.0 / (1.0 + kappa), dL, dU, estricta)
        out = EE[COLUMNAS_E].copy()
        out["accion"] = np.where(tau_all < 0, "ninguna", np.where(a == 1, "I", "R"))
        out["t_dec"] = np.where(tau_all < 0, -1, tau_all + n * L_all)
        out["n_dec"] = np.where(tau_all < 0, -1, n)
        return out

    # --- Versiones ------------------------------------------------------------------
    resumen, todas = [], {}
    for v in args.versiones:
        cond, previa_A, estricta = VERSIONES[v]
        LBF = LBF_por_tipo[cond]
        filas, decis = [], {}
        for kappa in KAPPAS:
            for pi0 in PI0S:
                prior = brp_v2.previa_en_alarma(pi0, d_F, d_D) if previa_A else pi0
                for politica, omega in OMEGA.items():
                    res = {}
                    for dL in GRILLA_D:
                        for dU in GRILLA_D:
                            dd = decisiones_brp(LBF, prior, kappa, omega, dL, dU, estricta)
                            dd["costo"] = costos(dd, kappa)
                            res[(dL, dU)] = dd
                    J_cfg = {k: costo_medio(r[ent], r.costo.to_numpy()[ent], pi0) for k, r in res.items()}
                    mejor = min(J_cfg, key=J_cfg.get)
                    dd = res[mejor]
                    decis[(kappa, pi0, politica)] = dd
                    for cj in CONJUNTOS:
                        g = dd[dd.conjunto == cj]
                        filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=politica,
                                          config=f"dL={mejor[0]:g},dU={mejor[1]:g}", previa_alarma=prior,
                                          espera_media_bloques=float(g.n_dec[g.n_dec >= 0].mean()),
                                          **metricas(g, g.costo.to_numpy(), pi0)))
            print(f"  {v}: kappa = {kappa:>3} listo ({time.time() - t0:.0f} s)")
        resv = pd.concat([fijas, pd.DataFrame(filas)], ignore_index=True)
        resv.to_csv(sal / f"resultados_por_celda_{v}.csv", index=False)
        todas[v] = (resv, decis)

        # Robustez, mapa y ganancia frente a la mejor referencia (como en 05)
        for cj in ("TEP-test", "3W", "3W-recal"):
            tt = resv[resv.conjunto == cj].pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
            aa = tt.div(tt.min(axis=1), axis=0) - 1
            gan = tt.idxmin(axis=1).value_counts()
            for q in POLITICAS:
                resumen.append(dict(version=v, conjunto=cj, politica=q, arrep_max=aa[q].max(),
                                    arrep_medio=aa[q].mean(), celdas_ganadas=int(gan.get(q, 0))))
        t = resv[resv.conjunto == "TEP-test"].pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
        amb = t.reset_index()
        amb["ambiguedad"] = brp.logit(amb.pi0) - brp.logit(1 / (1 + amb.kappa))
        amb["mejor_base"] = amb[SIMPLES].min(axis=1)
        amb["pol_mejor_base"] = amb[SIMPLES].idxmin(axis=1)
        amb["mejor"] = t.idxmin(axis=1).to_numpy()
        for q in ("P6", "P7"):
            amb[f"ganancia_{q}"] = 1 - amb[q] / amb.mejor_base
        amb.to_csv(sal / f"ganancia_vs_ambiguedad_{v}.csv", index=False)

    rob = pd.DataFrame(resumen)
    rob.to_csv(sal / "robustez_por_version.csv", index=False)

    # --- AUC de la evidencia temporal: enviada frente a condicional en z_1 --------------
    filas_auc = []
    for cond, LBF in LBF_por_tipo.items():
        LB = LBF[:len(E)]
        for cj in ("TEP-test", "3W"):
            en = (E.conjunto == cj).to_numpy() & (E.tau0 >= 0).to_numpy()
            dmask = en & (E.clase == "deriva").to_numpy()
            for st in ("abrupta", "gradual", "valvula"):
                fmask = en & (E.clase == "falla").to_numpy() & (E.subtipo == st).to_numpy()
                if not fmask.any() or not dmask.any():
                    continue
                f = dict(evidencia="condicional_z1" if cond else "enviada", conjunto=cj, falla=st,
                         n_falla=int(fmask.sum()), n_deriva=int(dmask.sum()))
                for n in (5, 10, 20):
                    f[f"auc_n{n}"] = _auc(LB[fmask, n - 1], LB[dmask, n - 1])
                filas_auc.append(f)
    auc = pd.DataFrame(filas_auc)
    auc.to_csv(sal / "auc_por_version.csv", index=False)

    # --- Cambios de decisión frente a la versión enviada (caso base y celda ambigua) -----
    filas_cambio = []
    if "V0_original" in todas:
        _, d0 = todas["V0_original"]
        for v, (_, dv) in todas.items():
            for (kappa, pi0) in ((KAPPA_BASE, PI0_BASE), (KAPPA_SENS, PI0_SENS)):
                for q in OMEGA:
                    a0, a1 = d0[(kappa, pi0, q)], dv[(kappa, pi0, q)]
                    for cj in ("TEP-test", "3W"):
                        mk = (a0.conjunto == cj).to_numpy()
                        filas_cambio.append(dict(version=v, kappa=kappa, pi0=pi0, politica=q, conjunto=cj,
                                                 decisiones_cambiadas=float(np.mean(
                                                     a0.accion.to_numpy()[mk] != a1.accion.to_numpy()[mk]))))
    cambios = pd.DataFrame(filas_cambio)
    cambios.to_csv(sal / "cambios_de_decision.csv", index=False)

    # --- Control: V0 debe reproducir lo publicado ------------------------------------
    pub = DIR_PUBLICADO / "robustez.csv"
    if pub.exists() and "V0_original" in todas:
        p0 = pd.read_csv(pub)
        r0 = rob[rob.version == "V0_original"].merge(p0, on=["conjunto", "politica"], suffixes=("", "_pub"))
        dif = float(np.nanmax(np.abs(r0.arrep_max - r0.arrep_max_pub)))
        print(f"\nCONTROL: diferencia máxima con robustez.csv publicado = {dif:.2e} "
              f"({'OK, se reproduce' if dif < 1e-9 else 'REVISAR: no se reproduce'})")

    # --- Resumen en pantalla -------------------------------------------------------------
    pd.set_option("display.width", 200)
    print(f"\nPrevia en la alarma: d_F = {d_F:.4f}, d_D = {d_D:.4f}. Ejemplos pi0 -> pi0_A: "
          + ", ".join(f"{p:g} -> {brp_v2.previa_en_alarma(p, d_F, d_D):.4f}" for p in PI0S))
    print("\nRobustez, TEP-prueba (arrepentimiento máximo / medio / celdas ganadas):")
    r = rob[rob.conjunto == "TEP-test"]
    print(r.pivot(index="politica", columns="version", values="arrep_max").round(4).to_string())
    print(r.pivot(index="politica", columns="version", values="arrep_medio").round(4).to_string())
    print(r.pivot(index="politica", columns="version", values="celdas_ganadas").to_string())
    print("\nRobustez, 3W y 3W-recal (arrepentimiento máximo):")
    for cj in ("3W", "3W-recal"):
        print(cj)
        print(rob[rob.conjunto == cj].pivot(index="politica", columns="version", values="arrep_max")
              .round(4).to_string())
    print("\nGanancia de BRP-TS (P7) y BRP-T (P6) frente a la mejor referencia, TEP-prueba:")
    for v in todas:
        a = pd.read_csv(sal / f"ganancia_vs_ambiguedad_{v}.csv").sort_values("ambiguedad")
        print(f"--- {v}")
        print(a[["kappa", "pi0", "ambiguedad", "pol_mejor_base", "mejor", "ganancia_P6", "ganancia_P7"]]
              .round(4).to_string(index=False))
    print("\nAUC de la evidencia temporal (enviada frente a condicional en z_1):")
    print(auc.round(3).to_string(index=False))
    if len(cambios):
        print("\nProporción de decisiones que cambian frente a la versión enviada:")
        print(cambios.round(4).to_string(index=False))
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
