"""Paso 5 — Calibra las políticas, calcula costos y produce tablas y figuras.

Lee las salidas de 04_politicas.py y:
  1. Calibra con los episodios de ENTRENAMIENTO del TEP (sin mirar validación ni prueba):
       - previas del BRP por Bayes empírico (beta, gamma, T_b, sigma2) y rho por fuente;
       - densidades f_F(S), f_D(S) del índice de dispersión (kernel gaussiano);
       - parámetro de P1-P4 y umbral de P5 que minimizan el costo medio;
       - umbrales (p_L, p_U) de P6 y P7, para cada celda (kappa, pi0).
  2. Evalúa en TEP validación y prueba, y en el 3W completo SIN reajustar (portabilidad).
  3. Mapa de sensibilidad kappa x pi0: mejor política y arrepentimiento relativo.
  4. Portabilidad: arrepentimiento en 3W frente a calibrar con el propio 3W (a posteriori).
  5. Sensibilidad a las previas del BRP-TS (umbrales fijos).
  6. Tablas LaTeX (booktabs) para Overleaf y figuras PDF/PNG.

Costo realizado de un episodio (ec. 12 del manuscrito, unidades de C_FA = 1):
  falla:  intervenir -> C_I + c_F * d      reentrenar o sin alarma -> C_M + c_F * d
  deriva: intervenir -> C_FA + C_R + c_D*w  reentrenar -> C_R + c_D*w   sin alarma -> 0
  d = bloques desde el inicio de la falla hasta la decisión (o hasta el fin del registro);
      los bloques entre la alarma y la decisión (falla ya señalada) cuestan ETA * c_F,
  w = bloques de alarma sin resolver (decisión - alarma),
  C_M = C_I + kappa * C_FA  y  c_F = C_M / T_M  (C_M = c_F * E[T_M], sección 2).

El costo medio para una tasa base pi0 pondera las clases:
  J = pi0 * media(costo | falla) + (1 - pi0) * media(costo | deriva).

Uso:
    python 02_scripts/05_evaluar.py
    python 02_scripts/05_evaluar.py --sufijo _muestra6     # si 04 se corrió con --muestra 6
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import brp  # noqa: E402

pol = importlib.import_module("04_politicas")

DIR_SALIDA = cfg.DIR_RESULTADOS / "03_evaluacion"

# --- Estructura de costos (caso base; unidades de C_FA) ---------------------------
C_FA, C_I, C_R = 1.0, 1.0, 0.2
T_M_BLOQUES = 50          # tiempo adicional hasta descubrir una falla enmascarada (bloques)
C_D_BLOQUE = 0.01         # costo por bloque de una alarma sin resolver tras un cambio legítimo
# Costo por bloque de una falla YA señalada y en diagnóstico, relativo a una falla no
# detectada: c_W = ETA * c_F. Con la alarma visible y el ingeniero notificado el daño
# suele ser menor (contención parcial), pero cuánto menor depende de la planta. El caso
# base usa ETA = 1 (supuesto conservador, no favorece esperar) y se reporta la
# sensibilidad con ETA < 1.
ETA_BASE = 1.0
ETAS_SENS = (0.5, 0.25)
KAPPAS = (1, 2, 5, 10, 20, 50, 100)
PI0S = (0.05, 0.1, 0.2, 0.3, 0.5)
KAPPA_BASE, PI0_BASE = 10, 0.2
# La sensibilidad a las previas se mide en una celda ambigua (pi0 cerca de p*): en las
# celdas donde la previa ya decide, el BRP actúa en el instante de la alarma sin usar
# la evidencia y la sensibilidad sería trivialmente cero.
KAPPA_SENS, PI0_SENS = 10, 0.1

# --- BRP ------------------------------------------------------------------------
N_MIN_BLOQUES = 3                                   # N_min: bloques posteriores a la transición
# La decisión de reentrenar se toma cuando la evidencia lo indica; el reajuste del
# modelo espera a tener N_min bloques posteriores a la transición. Esa espera es igual
# para toda política que reentrena (P1, P4, P5 también reentrenan con datos del
# transitorio), así que no se cuesta. Con True, BRP no puede declarar R antes de
# tenerlos (73 % de las derivas del TEP no los alcanzan en 10 h) y paga una espera
# que las demás políticas no pagan.
EXIGIR_N_MIN_PARA_DECIDIR = False
GRILLA_D = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, np.inf)   # distancia de p_L, p_U a p* en log-odds
OMEGA = {"P6": 0.0, "P7": 1.0}
LIMITE_LS = 5.0                                     # recorte de log f_F(S)/f_D(S)

COLUMNAS_E = ["id", "fuente", "clase", "subtipo", "conjunto", "inicio", "tau0", "L", "T"]
POLITICAS = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"]
NOMBRES = {"P0": "Static", "P1": "Always adapt", "P2": "Freeze on alarm", "P3": "MWPCA (N)",
           "P4": "ADWIN retrain", "P5": "Contribution (S)", "P6": "BRP-T", "P7": "BRP-TS"}
# Paleta categórica validada (8 posiciones, orden fijo) + marcador y trazo como codificación secundaria
COLORES = dict(zip(POLITICAS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]))
MARCAS = dict(zip(POLITICAS, ["o", "s", "^", "v", "D", "P", "X", "*"]))
TRAZOS = dict(zip(POLITICAS, [":", ":", "--", "--", "-.", "-.", "-", "-"]))


# ==============================================================================
# Costos y métricas
# ==============================================================================
def costos(d: pd.DataFrame, kappa: float, eta: float = ETA_BASE) -> np.ndarray:
    """Costo realizado por fila (necesita clase, accion, t_dec, inicio, tau0, L, T)."""
    C_M = C_I + kappa * C_FA
    c_F = C_M / T_M_BLOQUES
    acc = d["accion"].to_numpy()
    t_dec = d["t_dec"].to_numpy(float)
    ini, tau, L, T = (d[c].to_numpy(float) for c in ("inicio", "tau0", "L", "T"))
    decidio = acc != "ninguna"
    falla = d["clase"].to_numpy() == "falla"
    t_fin = np.where(decidio, t_dec, T)                       # fin del periodo que se cuesta
    t_senal = np.where((tau >= 0) & (tau < t_fin), tau, t_fin)  # desde aquí la falla está señalada
    d_oculta = np.clip(t_senal - ini, 0, None) / L
    d_diag = np.clip(t_fin - t_senal, 0, None) / L
    c_falla = c_F * (d_oculta + eta * d_diag) + np.where(acc == "I", C_I, C_M)
    w = np.where(decidio & (tau >= 0), np.clip(t_dec - tau, 0, None), 0) / L
    c_deriva = np.select([acc == "I", acc == "R"], [C_FA + C_R + C_D_BLOQUE * w, C_R + C_D_BLOQUE * w], 0.0)
    return np.where(falla, c_falla, c_deriva)


def costo_medio(d: pd.DataFrame, c: np.ndarray, pi0: float) -> tuple[float, float, float]:
    """J = pi0 * J_falla + (1 - pi0) * J_deriva. Dentro de cada clase, cada subtipo
    (abrupta, gradual, válvula) pesa lo mismo: así el resultado no depende de cuántos
    escenarios de cada tipo se incluyeron en el diseño experimental."""
    t = pd.DataFrame(dict(clase=d["clase"].to_numpy(), subtipo=d["subtipo"].to_numpy(), c=c))
    m = t.groupby(["clase", "subtipo"]).c.mean().groupby(level=0).mean()
    jf, jd = float(m.get("falla", np.nan)), float(m.get("deriva", np.nan))
    return pi0 * jf + (1 - pi0) * jd, jf, jd


def costo_escenario(d: pd.DataFrame, c: np.ndarray, pi0: float, st_f: str, st_d: str) -> float:
    """Costo del diseño 2x2: solo fallas del subtipo st_f frente a derivas del subtipo st_d."""
    cl, st = d["clase"].to_numpy(), d["subtipo"].to_numpy()
    f, dd = (cl == "falla") & (st == st_f), (cl == "deriva") & (st == st_d)
    if not f.any() or not dd.any():
        return np.nan
    return pi0 * float(c[f].mean()) + (1 - pi0) * float(c[dd].mean())


def metricas(d: pd.DataFrame, c: np.ndarray, pi0: float) -> dict:
    per = d["fuente"].map(pol.PERIODO_H).to_numpy(float)
    J, jf, jd = costo_medio(d, c, pi0)
    f = (d["clase"] == "falla").to_numpy()
    acc = d["accion"].to_numpy()
    t = d["t_dec"].to_numpy(float)
    ret = (t - d["inicio"].to_numpy(float)) * per
    persist = (t - d["tau0"].to_numpy(float)).clip(0) * per
    fI, dD = f & (acc == "I"), ~f & (acc != "ninguna") & (d["tau0"].to_numpy() >= 0)
    return dict(J=J, J_falla=jf, J_deriva=jd,
                enmascaramiento=float(np.mean(acc[f] == "R")) if f.any() else np.nan,
                no_detectada=float(np.mean(acc[f] == "ninguna")) if f.any() else np.nan,
                interv_falsa=float(np.mean(acc[~f] == "I")) if (~f).any() else np.nan,
                retardo_h=float(np.median(ret[fI])) if fI.any() else np.nan,
                alarma_persistente_h=float(np.median(persist[dD])) if dD.any() else np.nan,
                n_falla=int(f.sum()), n_deriva=int((~f).sum()))


def _auc(a: np.ndarray, b: np.ndarray) -> float:
    """AUC = P(A > B) + 0,5 P(A = B), ignorando NaN."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)))


# ==============================================================================
# Decisiones de P0-P5 (no dependen de kappa ni pi0) y de P6-P7 (sí dependen)
# ==============================================================================
def decisiones_fijas(reg: pd.DataFrame, E: pd.DataFrame, umbrales_S: np.ndarray) -> pd.DataFrame:
    base = reg[["id", "politica", "valor", "accion", "t_decision"]].rename(columns={"t_decision": "t_dec"})
    base["config"] = base["valor"].map(lambda v: "-" if pd.isna(v) else f"{v:g}")
    filas = [base.drop(columns="valor")]
    S, tau = E["S"].to_numpy(), E["tau0"].to_numpy()
    for s in umbrales_S:
        acc = np.where(tau < 0, "ninguna", np.where(S > s, "R", "I"))
        filas.append(pd.DataFrame(dict(id=E["id"], politica="P5", config=f"{s:.3f}", accion=acc, t_dec=tau)))
    return pd.concat(filas, ignore_index=True)


def decisiones_brp(E: pd.DataFrame, LBF: np.ndarray, OK: np.ndarray, lS: np.ndarray,
                   pi0: float, kappa: float, omega: float, d_L: float, d_U: float) -> pd.DataFrame:
    p_est = 1.0 / (1.0 + kappa)
    a, n = brp.decidir(LBF, OK, lS, pi0, omega, p_est, d_L, d_U)
    tau = E["tau0"].to_numpy()
    acc = np.where(tau < 0, "ninguna", np.where(a == 1, "I", "R"))
    t = np.where(tau < 0, -1, tau + n * E["L"].to_numpy())
    out = E[COLUMNAS_E].reset_index(drop=True).copy()
    out["accion"], out["t_dec"] = acc, t
    return out


# ==============================================================================
def preparar(dir_ent: Path, sufijo: str):
    import joblib
    meta = pd.read_csv(dir_ent / f"episodios_meta{sufijo}.csv")
    reg = pd.read_csv(dir_ent / f"registros_politicas{sufijo}.csv")
    tray = joblib.load(dir_ent / f"trayectorias{sufijo}.joblib")
    return meta, reg, tray


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entrada", type=Path, default=pol.DIR_SALIDA)
    p.add_argument("--sufijo", default="")
    p.add_argument("--salida", type=Path, default=DIR_SALIDA)
    args = p.parse_args()
    t0 = time.time()
    sal = args.salida
    (sal / "tablas").mkdir(parents=True, exist_ok=True)
    (sal / "figuras").mkdir(parents=True, exist_ok=True)

    meta, reg, tray = preparar(args.entrada, args.sufijo)
    normales = meta[meta.clase == "normal"]
    E = meta[meta.clase != "normal"].reset_index(drop=True)
    E["conjunto"] = np.where(E.fuente == "3W", "3W", "TEP-" + E.particion.astype(str))
    ent = (E.conjunto == "TEP-train").to_numpy()
    if not ent.any():
        sys.exit("No hay episodios de entrenamiento del TEP en la entrada.")

    # --- 1. Calibración de la evidencia (solo entrenamiento del TEP) --------------
    rho = (meta.groupby("fuente").rho_bloques.median().clip(0, 0.9).fillna(0).to_dict())
    zs = [np.asarray(tray[i]["z"], float) for i in E.id]
    zF = [z for z, e, c in zip(zs, ent, E.clase) if e and c == "falla"]
    zD = [z for z, e, c in zip(zs, ent, E.clase) if e and c == "deriva"]
    previas = brp.calibrar_previas(zF, zD, rho=rho.get("TEP", 0.0))
    print("Previas BRP (Bayes empírico, TEP entrenamiento):", previas)

    def matrices(pr_tep: brp.Previas, escala: np.ndarray | None = None, filas: pd.DataFrame | None = None):
        """log BF_n de cada episodio. `escala` multiplica las varianzas residuales
        (sigma2_F y sigma2_D) episodio por episodio: es la recalibración sin etiquetas."""
        filas = E if filas is None else filas
        zz = [np.asarray(tray[i]["z"], float) for i in filas.id]
        n_max = int(E.n_max.max()) if "n_max" in E else pol.N_BLOQUES
        LBF = np.full((len(filas), n_max), np.nan)
        OK = np.zeros((len(filas), n_max), dtype=bool)
        for k, (z, fuente) in enumerate(zip(zz, filas.fuente)):
            if len(z) == 0:
                continue
            f = 1.0 if escala is None else float(escala[k])
            pr = brp.replace(pr_tep, rho=rho.get(fuente, 0.0),     # rho: solo datos normales de la fuente
                             sigma2_F=pr_tep.sigma2_F * f, sigma2_D=pr_tep.sigma2_D * f)
            l, js = brp.trayectoria_log_bf(z, pr)
            LBF[k, :len(l)] = l
            OK[k, :len(l)] = ((np.arange(1, len(l) + 1) - js) >= N_MIN_BLOQUES) if EXIGIR_N_MIN_PARA_DECIDIR else True
        return LBF, OK

    LBF, OK = matrices(previas)
    S = E.S.to_numpy(float)
    okS = ent & ~np.isnan(S)
    kdeF = stats.gaussian_kde(S[okS & (E.clase == "falla").to_numpy()])
    kdeD = stats.gaussian_kde(S[okS & (E.clase == "deriva").to_numpy()])
    lS = np.zeros(len(E))
    m = ~np.isnan(S)
    lS[m] = np.clip(np.log(kdeF(S[m]) + 1e-300) - np.log(kdeD(S[m]) + 1e-300), -LIMITE_LS, LIMITE_LS)

    # --- 1a. Poder de discriminación de la evidencia (AUC, falla vs deriva) -----------
    # AUC = P(evidencia de una falla > evidencia de una deriva). Temporal: log BF_n con
    # varianza por hipótesis (modelo propuesto) y con varianza común (ablación).
    LBF_h, _ = matrices(previas.escalar(homocedastica=True))
    filas_auc = []
    for cj in ("TEP-test", "3W"):
        en = (E.conjunto == cj).to_numpy() & (E.tau0 >= 0).to_numpy()
        dmask = en & (E.clase == "deriva").to_numpy()
        for st in ("abrupta", "gradual", "valvula"):
            fmask = en & (E.clase == "falla").to_numpy() & (E.subtipo == st).to_numpy()
            if not fmask.any() or not dmask.any():
                continue
            f = dict(conjunto=cj, falla=st, n_falla=int(fmask.sum()), n_deriva=int(dmask.sum()))
            for n in (5, 10, 20):
                f[f"auc_T_n{n}"] = _auc(LBF[fmask, n - 1], LBF[dmask, n - 1])
            f["auc_T_n10_varcomun"] = _auc(LBF_h[fmask, 9], LBF_h[dmask, 9])
            f["auc_S"] = _auc(lS[fmask], lS[dmask])
            filas_auc.append(f)
    auc = pd.DataFrame(filas_auc)
    auc.to_csv(sal / "auc_evidencia.csv", index=False)
    print("\nDiscriminación falla vs deriva (AUC):")
    print(auc.round(2).to_string(index=False))

    # --- 1b. Recalibración SIN ETIQUETAS para el 3W (portabilidad) -----------------
    # La escala del ruido DESPUÉS de la alarma no se ve en la operación normal, pero sí
    # en el historial de alarmas de la planta aunque no se sepa su causa. Se estima
    # s2 = mediana de la varianza residual del modelo (F o D) que mejor ajusta cada
    # trayectoria, sin usar etiquetas, y se multiplican sigma2_F y sigma2_D del TEP por
    # s2_destino / s2_TEP (se conserva el cociente F/D aprendido en el TEP). Para no
    # usar el pozo evaluado, s2_destino se estima con los pozos de los OTROS pliegues.
    s2_tep = brp.escala_residual([np.asarray(tray[i]["z"], float) for i in E.id[ent]])
    w3 = (E.fuente == "3W").to_numpy()
    E3 = E[w3].copy()
    E3["conjunto"] = "3W-recal"
    escala3 = np.ones(len(E3))
    for k in sorted(E3.pliegue.dropna().unique()):
        otros = E3.id[E3.pliegue != k]
        s2 = brp.escala_residual([np.asarray(tray[i]["z"], float) for i in otros])
        escala3[(E3.pliegue == k).to_numpy()] = s2 / s2_tep
    LBF3, OK3 = matrices(previas, escala3, E3)
    print(f"Recalibración 3W sin etiquetas: s2_TEP = {s2_tep:.3f}; factor por pliegue = "
          f"{sorted(set(np.round(escala3, 3)))}")
    E = pd.concat([E, E3], ignore_index=True)
    LBF, OK = np.vstack([LBF, LBF3]), np.vstack([OK, OK3])
    lS = np.concatenate([lS, lS[w3]])
    ent = (E.conjunto == "TEP-train").to_numpy()

    # --- 2. Decisiones de P0-P5 ------------------------------------------------
    S0 = S[okS]
    umbrales_S = np.unique(np.quantile(S0, np.linspace(0, 1, 21)))
    umbrales_S = np.concatenate([[-np.inf], umbrales_S, [np.inf]])
    dec = decisiones_fijas(reg, E.drop_duplicates("id"), umbrales_S)
    dec = dec.merge(E[COLUMNAS_E], on="id")      # las filas del 3W se duplican en 3W y 3W-recal

    # --- 3. Calibración y evaluación por celda (kappa, pi0) ------------------------
    conjuntos = ["TEP-train", "TEP-val", "TEP-test", "3W", "3W-recal"]

    def correr(eta: float, completo: bool = True):
        """Calibra en TEP-train y evalúa en todas las celdas con el costo de espera eta."""
        filas, elegidos, filas_sub, filas_esc = [], {}, [], []
        dec_base_brp: dict = {}
        dec_sens_brp: dict = {}
        for kappa in KAPPAS:
            dec["costo"] = costos(dec, kappa, eta)
            for pi0 in PI0S:
                for politica in POLITICAS[:6]:
                    dp = dec[dec.politica == politica]
                    cal = dp[dp.conjunto == "TEP-train"]
                    J_cfg = {cf: costo_medio(g, g.costo.to_numpy(), pi0)[0] for cf, g in cal.groupby("config")}
                    mejor = min(J_cfg, key=J_cfg.get)
                    elegidos[(kappa, pi0, politica)] = mejor
                    for cj in conjuntos:
                        g = dp[(dp.config == mejor) & (dp.conjunto == cj)]
                        if len(g):
                            filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=politica, config=mejor,
                                              **metricas(g, g.costo.to_numpy(), pi0)))
                    # oráculo 3W (calibrado a posteriori en el propio 3W) para medir portabilidad
                    g3 = dp[dp.conjunto == "3W"]
                    if len(g3):
                        J3 = min(costo_medio(g, g.costo.to_numpy(), pi0)[0] for _, g in g3.groupby("config"))
                        filas.append(dict(kappa=kappa, pi0=pi0, conjunto="3W-oraculo", politica=politica,
                                          config="*", J=J3))
                for politica, omega in OMEGA.items():
                    resultados = {}
                    for dL in GRILLA_D:
                        for dU in GRILLA_D:
                            dd = decisiones_brp(E, LBF, OK, lS, pi0, kappa, omega, dL, dU)
                            dd["costo"] = costos(dd, kappa, eta)
                            resultados[(dL, dU)] = dd
                    J_cfg = {k: costo_medio(v[ent], v.costo.to_numpy()[ent], pi0)[0] for k, v in resultados.items()}
                    mejor = min(J_cfg, key=J_cfg.get)
                    elegidos[(kappa, pi0, politica)] = mejor
                    dd = resultados[mejor]
                    cfg_txt = f"dL={mejor[0]:g},dU={mejor[1]:g}"
                    for cj in conjuntos:
                        g = dd[dd.conjunto == cj]
                        filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=politica, config=cfg_txt,
                                          **metricas(g, g.costo.to_numpy(), pi0)))
                    J3 = min(costo_medio(v[v.conjunto == "3W"], v[v.conjunto == "3W"].costo.to_numpy(), pi0)[0]
                             for v in resultados.values())
                    filas.append(dict(kappa=kappa, pi0=pi0, conjunto="3W-oraculo", politica=politica, config="*", J=J3))
                    if kappa == KAPPA_BASE and pi0 == PI0_BASE:
                        dec_base_brp[politica] = (dd, mejor)
                    if kappa == KAPPA_SENS and pi0 == PI0_SENS:
                        dec_sens_brp[politica] = (dd, mejor)
                if completo and kappa == KAPPA_BASE and pi0 == PI0_BASE:   # desglose por subtipo y 2x2
                    for politica in POLITICAS:
                        if politica in OMEGA:
                            g_all = dec_base_brp[politica][0]
                        else:
                            g_all = dec[(dec.politica == politica) & (dec.config == elegidos[(kappa, pi0, politica)])]
                        for cj, g in g_all.groupby("conjunto"):
                            for st_f in ("abrupta", "gradual", "valvula"):
                                for st_d in ("abrupta", "gradual"):
                                    filas_esc.append(dict(conjunto=cj, falla=st_f, deriva=st_d, politica=politica,
                                                          J=costo_escenario(g, g.costo.to_numpy(), pi0, st_f, st_d)))
                        for (cj, cl, st), g in g_all.groupby(["conjunto", "clase", "subtipo"]):
                            acc = g.accion
                            filas_sub.append(dict(conjunto=cj, clase=cl, subtipo=st, politica=politica, n=len(g),
                                                  costo=g.costo.mean(), intervenir=(acc == "I").mean(),
                                                  reentrenar=(acc == "R").mean(),
                                                  sin_alarma=(acc == "ninguna").mean()))
            print(f"  eta = {eta:g}, kappa = {kappa:>3}: listo ({time.time() - t0:.0f} s)")
        return (pd.DataFrame(filas), pd.DataFrame(filas_sub), pd.DataFrame(filas_esc),
                dec_base_brp, dec_sens_brp)

    res, sub, esc, dec_base_brp, dec_sens_brp = correr(ETA_BASE)
    res.to_csv(sal / "resultados_por_celda.csv", index=False)
    sub.to_csv(sal / "desglose_subtipos_base.csv", index=False)
    esc.to_csv(sal / "escenarios_2x2_base.csv", index=False)

    # --- 4. Mapa de sensibilidad (TEP prueba) -------------------------------------
    t = res[res.conjunto == "TEP-test"].pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
    mejor = t.idxmin(axis=1)
    arrep = t.div(t.min(axis=1), axis=0) - 1
    mapa = arrep.add_prefix("arrep_").assign(mejor=mejor).reset_index()
    mapa.to_csv(sal / "mapa_sensibilidad_TEP_test.csv", index=False)
    # Valor de la evidencia según la ambigüedad a priori: distancia en log-odds entre
    # la tasa base pi0 y el umbral p* = 1/(1+kappa). Cerca de 0 la decisión a priori
    # es dudosa y esperar evidencia debería valer más.
    simples = ["P0", "P1", "P2", "P3", "P4", "P5"]
    amb = t.reset_index()
    amb["ambiguedad"] = brp.logit(amb.pi0) - brp.logit(1 / (1 + amb.kappa))
    amb["mejor_base"] = amb[simples].min(axis=1)
    amb["pol_mejor_base"] = amb[simples].idxmin(axis=1)
    for q in ("P6", "P7"):
        amb[f"ganancia_{q}"] = 1 - amb[q] / amb.mejor_base
    amb.to_csv(sal / "ganancia_vs_ambiguedad.csv", index=False)
    # Robustez: arrepentimiento máximo y medio de cada política sobre las 35 celdas
    rob = []
    for cj in ("TEP-test", "3W", "3W-recal"):
        tt = res[res.conjunto == cj].pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
        aa = tt.div(tt.min(axis=1), axis=0) - 1
        gan = tt.idxmin(axis=1).value_counts()
        for q in POLITICAS:
            rob.append(dict(conjunto=cj, politica=q, arrep_max=aa[q].max(), arrep_medio=aa[q].mean(),
                            celdas_ganadas=int(gan.get(q, 0))))
    rob = pd.DataFrame(rob)
    rob.to_csv(sal / "robustez.csv", index=False)

    # --- 5. Portabilidad 3W -------------------------------------------------------
    r3 = res[res.conjunto == "3W"].set_index(["kappa", "pi0", "politica"]).J
    rr3 = res[res.conjunto == "3W-recal"].set_index(["kappa", "pi0", "politica"]).J
    o3 = res[res.conjunto == "3W-oraculo"].set_index(["kappa", "pi0", "politica"]).J
    port = pd.DataFrame(dict(J_transferido=r3, J_recalibrado=rr3, J_oraculo=o3)).dropna()
    port["arrepentimiento"] = port.J_transferido / port.J_oraculo - 1
    port["arrepentimiento_recal"] = port.J_recalibrado / port.J_oraculo - 1
    port.reset_index().to_csv(sal / "portabilidad_3W.csv", index=False)

    # --- 6. Sensibilidad a las previas del BRP-TS (umbrales del caso base fijos) ----
    dd_base, (dL, dU) = dec_sens_brp["P7"]
    prueba = (E.conjunto == "TEP-test").to_numpy()
    variantes = [("calibrated", {}, 1.0), ("prior means x0.5", dict(f_media=0.5), 1.0),
                 ("prior means x2", dict(f_media=2.0), 1.0),
                 ("prior variances x0.25", dict(f_var=0.25), 1.0), ("prior variances x4", dict(f_var=4.0), 1.0),
                 ("$T_b$ grid -50%", dict(f_tb=0.5), 1.0), ("$T_b$ grid +50%", dict(f_tb=1.5), 1.0),
                 ("common residual variance", dict(homocedastica=True), 1.0),
                 ("$\\omega=0.5$", {}, 0.5), ("$\\omega=0$ (no spatial evidence)", {}, 0.0)]
    filas_s = []
    for nombre, kw, omega in variantes:
        LB, OKv = matrices(previas.escalar(**kw)) if kw else (LBF, OK)
        dv = decisiones_brp(E, LB, OKv, lS, PI0_SENS, KAPPA_SENS, omega, dL, dU)
        dv["costo"] = costos(dv, KAPPA_SENS)
        g = dv[prueba]
        J = costo_medio(g, g.costo.to_numpy(), PI0_SENS)[0]
        cambio = float(np.mean(g.accion.to_numpy() != dd_base[prueba].accion.to_numpy()))
        filas_s.append(dict(variante=nombre, J=J, decisiones_cambiadas=cambio))
    sens = pd.DataFrame(filas_s)
    sens["cambio_J_pct"] = (sens.J / sens.J.iloc[0] - 1) * 100
    sens.to_csv(sal / "sensibilidad_previas_P7.csv", index=False)

    # --- 6b. Sensibilidad al costo de espera (eta): se recalibra todo con cada eta -----
    filas_eta = []
    for eta in (ETA_BASE,) + tuple(ETAS_SENS):
        r_eta = res if eta == ETA_BASE else correr(eta, completo=False)[0]
        tt = r_eta[r_eta.conjunto == "TEP-test"].pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
        aa = tt.div(tt.min(axis=1), axis=0) - 1
        gan = tt.idxmin(axis=1).value_counts()
        mejor_simple = tt[["P0", "P1", "P2", "P3", "P4", "P5"]].min(axis=1)
        for q in POLITICAS:
            filas_eta.append(dict(eta=eta, politica=q, arrep_max=aa[q].max(), arrep_medio=aa[q].mean(),
                                  celdas_ganadas=int(gan.get(q, 0)),
                                  ganancia_max=float((1 - tt[q] / mejor_simple).max())))
    sens_eta = pd.DataFrame(filas_eta)
    sens_eta.to_csv(sal / "sensibilidad_eta.csv", index=False)

    # --- 7. ARL0 (episodios normales y tramo previo al cambio) ----------------------
    r = reg.merge(meta[["id", "fuente", "clase", "n_monitoreo_pre"]], on="id")
    r = r[r.n_monitoreo_pre > 0]
    arl = (r.groupby(["fuente", "politica", "valor"], dropna=False)
           .agg(muestras=("n_monitoreo_pre", "sum"), falsas=("falsas_pre", "sum")).reset_index())
    arl["ARL0_h"] = arl.muestras / arl.falsas.clip(lower=1) * arl.fuente.map(pol.PERIODO_H)
    arl.to_csv(sal / "arl0.csv", index=False)

    # --- 8. Tablas LaTeX y figuras --------------------------------------------------
    escribir_tablas(res, sub, port, sens, previas, sal, esc, rob, sens_eta, auc)
    figuras(res, mapa, E, LBF, lS, sal, amb)

    # --- 9. Copia de tablas y figuras al manuscrito (Overleaf) ---------------------
    import shutil
    man = cfg.RAIZ / "04_manuscrito"
    if sal == DIR_SALIDA and man.exists():
        for sub_dir, patron in (("tablas", "*.tex"), ("figuras", "*.pdf")):
            (man / sub_dir).mkdir(exist_ok=True)
            for f in (sal / sub_dir).glob(patron):
                shutil.copy2(f, man / sub_dir / f.name)
        print(f"Tablas y figuras copiadas a {man}/tablas y {man}/figuras")

    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Resultados en {sal}")
    base = res[(res.kappa == KAPPA_BASE) & (res.pi0 == PI0_BASE)]
    for cj in ("TEP-test", "3W"):
        b = base[base.conjunto == cj].set_index("politica")
        print(f"\nCaso base kappa={KAPPA_BASE}, pi0={PI0_BASE} — {cj}:")
        print(b[["config", "J", "enmascaramiento", "no_detectada", "interv_falsa", "retardo_h",
                 "alarma_persistente_h"]].round(3).to_string())
    e = esc[esc.conjunto == "TEP-test"].pivot_table(index=["falla", "deriva"], columns="politica", values="J")
    print("\nDiseño 2x2 (TEP prueba, caso base): costo J por escenario")
    print(e.reindex(columns=POLITICAS).round(2).to_string())
    print("\nGanancia del BRP frente a la mejor política de referencia (TEP prueba), por ambigüedad a priori:")
    print(amb.sort_values("ambiguedad")[["kappa", "pi0", "ambiguedad", "pol_mejor_base", "mejor_base", "P6", "P7",
                                        "ganancia_P6", "ganancia_P7"]].round(3).to_string(index=False))
    print("\nRobustez sobre las 35 celdas (arrepentimiento frente a la mejor política de cada celda):")
    print(rob.pivot(index="politica", columns="conjunto", values=["arrep_max", "arrep_medio", "celdas_ganadas"])
          .round(3).to_string())
    print("\nPortabilidad 3W (caso base): transferido, recalibrado sin etiquetas y óptimo a posteriori:")
    print(port.reset_index().query("kappa == @KAPPA_BASE and pi0 == @PI0_BASE")
          .set_index("politica").drop(columns=["kappa", "pi0"]).round(3).to_string())
    print("\nSensibilidad al costo de espera eta (TEP prueba):")
    print(sens_eta.pivot(index="politica", columns="eta", values=["arrep_max", "arrep_medio", "celdas_ganadas"])
          .round(3).to_string())
    print("\nMejor política por celda (TEP prueba):")
    print(mapa.pivot(index="kappa", columns="pi0", values="mejor").to_string())


# ==============================================================================
# Salidas para el manuscrito
# ==============================================================================
def _tex(df: pd.DataFrame, ruta: Path, caption: str, label: str, formatos: dict) -> None:
    cols = list(df.columns)
    ancha = len(cols) > 7 or sum(len(c) for c in cols) > 85   # tablas anchas: se ajustan al ancho de página
    lineas = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              "\\small"] + (["\\resizebox{\\textwidth}{!}{%"] if ancha else []) + [
              "\\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}", "\\toprule",
              " & ".join(cols) + " \\\\", "\\midrule"]
    for _, fila in df.iterrows():
        celdas = []
        for c in cols:
            v = fila[c]
            txt = formatos.get(c, "{}").format(v) if not (isinstance(v, float) and np.isnan(v)) else "--"
            celdas.append(txt.replace("%", "\\%"))          # % inicia un comentario en LaTeX
        lineas.append(" & ".join(celdas) + " \\\\")
    lineas += ["\\bottomrule", "\\end{tabular}"] + (["}"] if ancha else []) + ["\\end{table}", ""]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


def escribir_tablas(res, sub, port, sens, previas, sal: Path, esc: pd.DataFrame, rob: pd.DataFrame,
                    sens_eta: pd.DataFrame, auc: pd.DataFrame) -> None:
    fmt_pct = "{:.1%}".format
    base = res[(res.kappa == KAPPA_BASE) & (res.pi0 == PI0_BASE)]
    for cj, etiqueta in (("TEP-test", "tep"), ("3W", "3w")):
        b = base[base.conjunto == cj].set_index("politica").reindex(POLITICAS).reset_index()
        t = pd.DataFrame({"Policy": [f"{p} {NOMBRES[p]}" for p in b.politica],
                          "Cost $J$": b.J, "Masking": b.enmascaramiento, "Undetected": b.no_detectada,
                          "False interv.": b.interv_falsa, "Delay (h)": b.retardo_h,
                          "Pers. alarm (h)": b.alarma_persistente_h})
        _tex(t, sal / "tablas" / f"tabla_base_{etiqueta}.tex",
             f"Out-of-sample results, {'Tennessee Eastman test partition' if cj == 'TEP-test' else '3W (transfer, no re-tuning)'}, "
             f"$\\kappa={KAPPA_BASE}$, $\\pi_0={PI0_BASE}$. Costs in units of $C_{{FA}}$.",
             f"tab:base_{etiqueta}",
             {"Cost $J$": "{:.2f}", "Masking": "{:.1%}", "Undetected": "{:.1%}", "False interv.": "{:.1%}",
              "Delay (h)": "{:.1f}", "Pers. alarm (h)": "{:.1f}"})
    # portabilidad en el caso base
    pb = port.reset_index()
    pb = pb[(pb.kappa == KAPPA_BASE) & (pb.pi0 == PI0_BASE)].set_index("politica").reindex(POLITICAS).reset_index()
    _tex(pd.DataFrame({"Policy": [f"{p} {NOMBRES[p]}" for p in pb.politica], "$J$ transferred": pb.J_transferido,
                       "Regret": pb.arrepentimiento, "$J$ label-free recal.": pb.J_recalibrado,
                       "Regret (recal.)": pb.arrepentimiento_recal, "$J$ hindsight": pb.J_oraculo}),
         sal / "tablas" / "tabla_portabilidad.tex",
         f"Portability to 3W ($\\kappa={KAPPA_BASE}$, $\\pi_0={PI0_BASE}$). Transferred: calibrated on Tennessee "
         "Eastman only. Label-free recalibration: residual variances of BRP rescaled with the unlabelled "
         "post-alarm trajectories of the other wells (leave-wells-out); it only affects P6 and P7. "
         "Regret relative to the best calibration chosen with hindsight on 3W.",
         "tab:portability", {"$J$ transferred": "{:.2f}", "Regret": "{:.1%}", "$J$ label-free recal.": "{:.2f}",
                              "Regret (recal.)": "{:.1%}", "$J$ hindsight": "{:.2f}"})
    s = sens.rename(columns={"variante": "Perturbation", "J": "Cost $J$", "cambio_J_pct": "$\\Delta J$ (\\%)",
                             "decisiones_cambiadas": "Changed decisions"})
    s = s[["Perturbation", "Cost $J$", "$\\Delta J$ (\\%)", "Changed decisions"]]
    _tex(s, sal / "tablas" / "tabla_sensibilidad_previas.tex",
         f"Sensitivity of BRP-TS to its hyperparameters (TEP test, $\\kappa={KAPPA_SENS}$, $\\pi_0={PI0_SENS}$; "
         "thresholds fixed at their calibrated values).",
         "tab:prior_sensitivity", {"Cost $J$": "{:.3f}", "$\\Delta J$ (\\%)": "{:+.1f}",
                                   "Changed decisions": "{:.1%}"})
    s2 = sub[sub.conjunto == "TEP-test"].pivot_table(index=["clase", "subtipo"], columns="politica",
                                                     values="costo").reindex(columns=POLITICAS).reset_index()
    s2.insert(0, "Episode", s2.clase.map({"falla": "Fault", "deriva": "Drift"}) + ", " + s2.subtipo.map(
        {"abrupta": "abrupt", "gradual": "gradual", "valvula": "sticking valve"}))
    s2 = s2.drop(columns=["clase", "subtipo"])
    _tex(s2, sal / "tablas" / "tabla_subtipos.tex",
         f"Mean realised cost by episode type, TEP test ($\\kappa={KAPPA_BASE}$, $\\pi_0={PI0_BASE}$).",
         "tab:subtypes", {p: "{:.2f}" for p in POLITICAS})
    e = esc[esc.conjunto == "TEP-test"].pivot_table(index=["falla", "deriva"], columns="politica",
                                                     values="J").reindex(columns=POLITICAS).reset_index()
    nom = {"abrupta": "abrupt", "gradual": "gradual", "valvula": "sticking valve"}
    e.insert(0, "Fault vs drift", e.falla.map(nom) + " vs " + e.deriva.map(nom))
    _tex(e.drop(columns=["falla", "deriva"]), sal / "tablas" / "tabla_escenarios_2x2.tex",
         f"Mean cost in each scenario of the experimental design, TEP test ($\\kappa={KAPPA_BASE}$, "
         f"$\\pi_0={PI0_BASE}$). Policies calibrated once on all training episodes.",
         "tab:scenarios", {p: "{:.2f}" for p in POLITICAS})
    rr = rob.pivot(index="politica", columns="conjunto", values=["arrep_max", "arrep_medio", "celdas_ganadas"])
    rr = rr.reindex(POLITICAS)
    tr = pd.DataFrame({"Policy": [f"{q} {NOMBRES[q]}" for q in POLITICAS],
                       "TEP max regret": rr[("arrep_max", "TEP-test")].to_numpy(),
                       "TEP mean regret": rr[("arrep_medio", "TEP-test")].to_numpy(),
                       "TEP cells won": rr[("celdas_ganadas", "TEP-test")].to_numpy(),
                       "3W max regret": rr[("arrep_max", "3W")].to_numpy(),
                       "3W mean regret": rr[("arrep_medio", "3W")].to_numpy(),
                       "3W cells won": rr[("celdas_ganadas", "3W")].to_numpy(),
                       "3W-recal. max regret": rr[("arrep_max", "3W-recal")].to_numpy(),
                       "3W-recal. mean regret": rr[("arrep_medio", "3W-recal")].to_numpy()})
    _tex(tr, sal / "tablas" / "tabla_robustez.tex",
         "Robustness over the 35 cells of the sensitivity map ($\\kappa\\times\\pi_0$): maximum and mean regret "
         "relative to the best policy in each cell, and number of cells in which each policy is best.",
         "tab:robustness", {"TEP max regret": "{:.1%}", "TEP mean regret": "{:.1%}", "TEP cells won": "{:.0f}",
                            "3W max regret": "{:.1%}", "3W mean regret": "{:.1%}", "3W cells won": "{:.0f}",
                            "3W-recal. max regret": "{:.1%}", "3W-recal. mean regret": "{:.1%}"})
    se = sens_eta.pivot(index="politica", columns="eta", values=["arrep_max", "arrep_medio"]).reindex(POLITICAS)
    etas = sorted(sens_eta.eta.unique(), reverse=True)
    te = pd.DataFrame({"Policy": [f"{q} {NOMBRES[q]}" for q in POLITICAS]})
    fmt_e = {}
    for e_ in etas:
        te[f"max, $\\eta={e_:g}$"] = se[("arrep_max", e_)].to_numpy()
        te[f"mean, $\\eta={e_:g}$"] = se[("arrep_medio", e_)].to_numpy()
        fmt_e[f"max, $\\eta={e_:g}$"] = fmt_e[f"mean, $\\eta={e_:g}$"] = "{:.1%}"
    _tex(te, sal / "tablas" / "tabla_sensibilidad_eta.tex",
         "Sensitivity to the cost of waiting while an alarm is under diagnosis ($c_W=\\eta\\,c_F$). All policies "
         "are re-calibrated for each $\\eta$. Maximum and mean regret over the 35 cells, TEP test.",
         "tab:eta", fmt_e)
    nom = {"abrupta": "abrupt", "gradual": "progressive", "valvula": "sticking valve"}
    ta = pd.DataFrame({"Data": auc.conjunto.str.replace("TEP-test", "TEP test"),
                       "Fault type vs drift": auc.falla.map(nom),
                       "$n_F$ / $n_D$": auc.n_falla.astype(str) + " / " + auc.n_deriva.astype(str),
                       "$n=5$": auc.auc_T_n5, "$n=10$": auc.auc_T_n10, "$n=20$": auc.auc_T_n20,
                       "$n=10$, common var.": auc.auc_T_n10_varcomun, "Spatial $S$": auc.auc_S})
    _tex(ta, sal / "tablas" / "tabla_auc.tex",
         "Discrimination between faults and legitimate drift (AUC) of the temporal evidence $\\log\\mathrm{BF}_n$ "
         "after $n$ blocks, of the same evidence with a common residual variance (ablation), and of the spatial "
         "evidence $S$. Out-of-sample; 3W without re-tuning.",
         "tab:auc", {"$n=5$": "{:.2f}", "$n=10$": "{:.2f}", "$n=20$": "{:.2f}",
                     "$n=10$, common var.": "{:.2f}", "Spatial $S$": "{:.2f}"})
    (sal / "tablas" / "previas_calibradas.txt").write_text(repr(previas), encoding="utf-8")


def figuras(res, mapa, E, LBF, lS, sal: Path, amb: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#2b2b29", "xtick.color": "#5c5b56",
                         "ytick.color": "#5c5b56", "axes.grid": True, "grid.color": "#e6e5e0",
                         "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300})

    # (a) Costo medio vs kappa, pi0 base, TEP prueba
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    r = res[(res.conjunto == "TEP-test") & (res.pi0 == PI0_BASE)]
    for p in POLITICAS:
        g = r[r.politica == p].sort_values("kappa")
        ax.plot(g.kappa, g.J / (C_I + g.kappa), TRAZOS[p], color=COLORES[p], marker=MARCAS[p], markersize=5,
                linewidth=1.6, label=f"{p} {NOMBRES[p]}")
    ax.set_xscale("log")
    ax.set_xticks(KAPPAS, [str(k) for k in KAPPAS])
    ax.set_xlabel(r"Cost ratio $\kappa=(C_M-C_I)/C_{FA}$")
    ax.set_ylabel(r"Mean cost / $C_M$")
    ax.set_title(f"TEP test partition, $\\pi_0={PI0_BASE}$", loc="left", fontsize=9)
    ax.legend(ncol=2, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(sal / "figuras" / f"costo_vs_kappa.{ext}")
    plt.close(fig)

    # (b) Mapa: arrepentimiento del BRP-TS y mejor política por celda
    piv = mapa.pivot(index="kappa", columns="pi0", values="arrep_P7") * 100
    best = mapa.pivot(index="kappa", columns="pi0", values="mejor")
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("azul", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    im = ax.imshow(piv.to_numpy(), cmap=cmap, aspect="auto", vmin=0, vmax=max(1.0, float(np.nanmax(piv.to_numpy()))))
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index])
    ax.set_xlabel(r"Base rate of faults $\pi_0$")
    ax.set_ylabel(r"Cost ratio $\kappa$")
    ax.grid(False)
    vmax = im.get_clim()[1]
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{best.iat[i, j]}\n{v:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 * vmax else "#2b2b29")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Regret of BRP-TS (%)")
    ax.set_title("Best policy per cell (label) and regret of P7", loc="left", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(sal / "figuras" / f"mapa_sensibilidad.{ext}")
    plt.close(fig)

    # (b2) Ganancia del BRP frente a la mejor política de referencia, según la ambigüedad
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    ax.axhline(0, color="#8a8984", linewidth=1)
    ax.axvline(0, color="#8a8984", linewidth=1, linestyle=":")
    for q in ("P6", "P7"):
        ax.scatter(amb.ambiguedad, amb[f"ganancia_{q}"] * 100, s=70 if MARCAS[q] == "*" else 34,
                   color=COLORES[q], marker=MARCAS[q],
                   edgecolor="white", linewidth=0.6, label=f"{q} {NOMBRES[q]}", zorder=3)
    ax.set_xlabel(r"Prior ambiguity  $\mathrm{logit}\,\pi_0-\mathrm{logit}\,p^\ast$")
    ax.set_ylabel("Cost reduction vs best benchmark (%)")
    ax.set_title("TEP test: value of the evidence is largest when the prior sits at the threshold",
                 loc="left", fontsize=9)
    ax.text(0.01, 0.03, "prior favours retraining", transform=ax.transAxes, fontsize=7, color="#5c5b56")
    ax.text(0.99, 0.03, "prior favours intervening", transform=ax.transAxes, fontsize=7, color="#5c5b56",
            ha="right")
    ax.legend(fontsize=7.5, loc="lower center")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(sal / "figuras" / f"ganancia_vs_ambiguedad.{ext}")
    plt.close(fig)

    # (c) Trayectorias de p_n (sin evidencia espacial) para episodios de prueba
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
    prueba = (E.conjunto == "TEP-test").to_numpy()
    for ax, (clase, subtipo, color, titulo) in zip(axs, (("falla", "gradual", "#e34948", "Progressive fault (IDV13)"),
                                                          ("deriva", "gradual", "#2a78d6", "Legitimate drift (ramped set-point)"))):
        sel = np.flatnonzero(prueba & (E.clase == clase).to_numpy() & (E.subtipo == subtipo).to_numpy())
        for k in sel[:25]:
            lo = brp.logit(PI0_BASE) + LBF[k]
            ax.plot(np.arange(1, len(lo) + 1), 1 / (1 + np.exp(-lo)), color=color, alpha=0.35, linewidth=1)
        ax.axhline(1 / (1 + KAPPA_BASE), color="#5c5b56", linewidth=1, linestyle="--")
        ax.text(20, 1 / (1 + KAPPA_BASE) + 0.04, f"$p^*$ ($\\kappa={KAPPA_BASE}$)", fontsize=7, color="#5c5b56",
                ha="right")
        ax.set_title(titulo, loc="left", fontsize=9)
        ax.set_xlabel("Blocks after the alarm")
    axs[0].set_ylabel(r"$\Pr(\mathcal{F}\mid$trajectory$)$")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(sal / "figuras" / f"trayectorias_pn.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
