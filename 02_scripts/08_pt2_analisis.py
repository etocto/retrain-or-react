"""Revisión JPC — PT2: análisis nuevos sobre el monitor actual (sin volver a simular).

Cada parte responde a comentarios concretos de los revisores. Lee 03_resultados/02_politicas/
(salida de 04) y escribe en 03_resultados/05_revision/pt2/. No modifica nada existente.

  calibracion   R1.3  ¿Están calibradas las probabilidades p_n cerca de p*? (confiabilidad, Brier, ECE)
  espera        R1.5  ¿Cuánto ahorra esperar frente a decidir en el instante de la alarma?
  ablacion      R1.5  ¿Por qué P6 gana celdas si quitar S a P7 cuesta +18 %?
  especificacion R2, R4.3  Umbrales ajustados con kappa y pi0 equivocados (x0,5 y x2)
  monitor_comun R4.5  Todas las reglas sobre el mismo monitor estático y las mismas alarmas
  subtipos      R2.2, R2.3  Resultados por tipo de episodio y cambios no vistos en entrenamiento
  ruido         R2.4  Diagnóstico de residuos y sensibilidad a ruido no gaussiano, AR(2), heterocedástico
  reescalado    R3.5  Por qué BRP-T y BRP-TS responden distinto al reescalado sin etiquetas (3W)

Uso (desde la carpeta raíz del proyecto, en la terminal de VS Code):
    python 02_scripts/08_pt2_analisis.py                          # todo, versión corregida (V4)
    python 02_scripts/08_pt2_analisis.py --version V0_original    # todo, versión enviada
    python 02_scripts/08_pt2_analisis.py --partes espera ablacion # solo algunas partes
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
import revision_comun as rc  # noqa: E402

PARTES = ["calibracion", "espera", "ablacion", "especificacion", "monitor_comun", "subtipos", "ruido",
          "reescalado"]
SEMILLA = 2026


def _fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "legend.frameon": False, "savefig.dpi": 300})
    return plt


def _guardar(fig, ruta: Path) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(ruta.with_suffix(f".{ext}"), bbox_inches="tight")


def _corregidas(ctx: rc.Contexto) -> dict:
    """Ajuste correcto de todas las políticas en cada celda (como 05): {(kappa, pi0, pol): DataFrame}."""
    if "correctas" in ctx._cache:
        return ctx._cache["correctas"]
    out = {}
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            for q in rc.SIMPLES:
                out[(kappa, pi0, q)] = ctx.ajustar_fija(q, kappa, pi0)[0]
            for q in rc.OMEGA:
                out[(kappa, pi0, q)] = ctx.ajustar_brp(q, kappa, pi0)[0]
    ctx._cache["correctas"] = out
    return out


def _J(d: pd.DataFrame, cj: str, pi0: float) -> float:
    g = d[d.conjunto == cj]
    return rc.costo_medio(g, g.costo.to_numpy(), pi0)


# ==============================================================================
# 1. Calibración de p_n (R1.3)
# ==============================================================================
def parte_calibracion(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    """Confiabilidad de p_n en las alarmas de TEP-prueba. Los episodios se ponderan para que la
    proporción de fallas entre las alarmas sea la que corresponde a pi0 (con las tasas de detección
    de la propia partición de prueba) y cada subtipo pese lo mismo dentro de su clase."""
    E = ctx.E.iloc[:ctx.n_base]
    sel = (E.conjunto == "TEP-test").to_numpy() & (E.tau0 >= 0).to_numpy()
    Et = E[sel]
    y = (Et.clase == "falla").to_numpy().astype(float)
    todos = E[(E.conjunto == "TEP-test").to_numpy()]
    dett = todos.assign(det=todos.tau0 >= 0).groupby(["clase", "subtipo"]).det.mean().groupby(level=0).mean()
    filas, curvas = [], []
    for version, (cond, previa_A, _) in rc.VERSIONES.items():
        LBF = ctx.LBF[cond][:ctx.n_base][sel]
        lS = ctx.lS[:ctx.n_base][sel]
        for pi0 in (0.1, 0.2, 0.5):
            piA_true = brp_v2.previa_en_alarma(pi0, float(dett["falla"]), float(dett["deriva"]))
            prior = brp_v2.previa_en_alarma(pi0, ctx.d_F, ctx.d_D) if previa_A else pi0
            # pesos: clase con proporción piA_true, subtipos iguales dentro de cada clase
            w = np.zeros(len(Et))
            for cl, pc in (("falla", piA_true), ("deriva", 1 - piA_true)):
                mk = (Et.clase == cl).to_numpy()
                subs = Et.subtipo[mk].unique()
                for st in subs:
                    ms = mk & (Et.subtipo == st).to_numpy()
                    w[ms] = pc / len(subs) / ms.sum()
            for q, omega in rc.OMEGA.items():
                for n in (0, 5, 10, 20):
                    lb = np.zeros(len(Et)) if n == 0 else LBF[:, n - 1]
                    ok = ~np.isnan(lb)
                    lo = brp.logit(prior) + lb[ok] + omega * lS[ok]
                    p = 1 / (1 + np.exp(-lo))
                    ww, yy = w[ok] / w[ok].sum(), y[ok]
                    brier = float(np.sum(ww * (p - yy) ** 2))
                    bins = np.clip((p * 10).astype(int), 0, 9)
                    ece = 0.0
                    for b in range(10):
                        mb = bins == b
                        if mb.any():
                            wb = ww[mb].sum()
                            obs = np.sum(ww[mb] * yy[mb]) / wb
                            pred = np.sum(ww[mb] * p[mb]) / wb
                            ece += wb * abs(obs - pred)
                            curvas.append(dict(version=version, pi0=pi0, politica=q, n=n, bin=b, peso=wb,
                                               p_predicha=pred, frecuencia_observada=obs))
                    # banda alrededor de p* para kappa = 10 (|logit p - logit p*| < 1)
                    lps = brp.logit(1 / 11)
                    mbanda = np.abs(lo - lps) < 1.0
                    if mbanda.any():
                        wb = ww[mbanda]
                        obs_b = float(np.sum(wb * yy[mbanda]) / wb.sum())
                        pred_b = float(np.sum(wb * p[mbanda]) / wb.sum())
                    else:
                        obs_b = pred_b = np.nan
                    filas.append(dict(version=version, pi0=pi0, prevalencia_en_alarmas=piA_true, politica=q,
                                      n=n, episodios=int(ok.sum()), brier=brier, ece=ece,
                                      banda_pstar_k10_pred=pred_b, banda_pstar_k10_obs=obs_b,
                                      banda_pstar_k10_peso=float(ww[mbanda].sum())))
    t = pd.DataFrame(filas)
    t.to_csv(sal / "calibracion_pn.csv", index=False)
    cv = pd.DataFrame(curvas)
    cv.to_csv(sal / "calibracion_curvas.csv", index=False)
    plt = _fig()
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    for ax, version in zip(axs, rc.VERSIONES):
        for n, color in ((5, "#86b6ef"), (10, "#3987e5"), (20, "#0d366b")):
            c = cv[(cv.version == version) & (cv.pi0 == 0.2) & (cv.politica == "P7") & (cv.n == n)]
            ax.plot(c.p_predicha, c.frecuencia_observada, marker="o", markersize=3.5, color=color,
                    label=f"n = {n}")
        ax.plot([0, 1], [0, 1], ":", color="#8a8984")
        ax.axvline(1 / 11, color="#8a8984", linestyle="--", linewidth=0.8)
        ax.set_title(f"BRP-TS, {version}, $\\pi_0=0.2$", loc="left", fontsize=8.5)
        ax.set_xlabel("Predicted $p_n$")
    axs[0].set_ylabel("Observed fault frequency (weighted)")
    axs[0].legend(fontsize=7.5)
    _guardar(fig, sal / "fig_calibracion")
    plt.close(fig)
    return t


# ==============================================================================
# 2. Valor de esperar frente a decidir en la alarma (R1.5)
# ==============================================================================
def parte_espera(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    """Sobre las mismas alarmas: política secuencial ajustada frente a decidir en n = 0 con la
    misma previa (y S en BRP-TS). Decidir en n = 0 equivale a d_L = d_U = 0."""
    cor = _corregidas(ctx)
    filas = []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            for q, omega in rc.OMEGA.items():
                dseq = cor[(kappa, pi0, q)]
                dimm = ctx.decisiones_brp(kappa, ctx.previa(pi0), omega, 0.0, 0.0)
                dimm["costo"] = rc.costos(dimm, kappa)
                for cj in ("TEP-test", "3W"):
                    Js, Ji = _J(dseq, cj, pi0), _J(dimm, cj, pi0)
                    g = dseq[(dseq.conjunto == cj) & (dseq.n_dec >= 0)]
                    gi = dimm[(dimm.conjunto == cj) & (dimm.n_dec >= 0)]
                    filas.append(dict(kappa=kappa, pi0=pi0, politica=q, conjunto=cj, J_secuencial=Js,
                                      J_en_alarma=Ji, ahorro_por_esperar=1 - Js / Ji,
                                      espera_media_bloques=float(g.n_dec.mean()),
                                      frac_decide_en_alarma=float((g.n_dec == 0).mean()),
                                      decisiones_distintas=float(np.mean(g.accion.to_numpy() != gi.accion.to_numpy())),
                                      ambiguedad=float(brp.logit(pi0) - brp.logit(1 / (1 + kappa)))))
    t = pd.DataFrame(filas)
    t.to_csv(sal / "valor_de_esperar.csv", index=False)
    return t


# ==============================================================================
# 3. P6 frente a la ablación de S (R1.5)
# ==============================================================================
def parte_ablacion(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    """En cada celda: P7 ajustado; P7 con omega = 0 y los umbrales de P7 (la ablación de la Tabla de
    sensibilidad); P6 con sus propios umbrales. Separa el efecto de quitar S del de reajustar umbrales."""
    filas = []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            d7, u7 = ctx.ajustar_brp("P7", kappa, pi0)
            d6, u6 = ctx.ajustar_brp("P6", kappa, pi0)
            dab = ctx.decisiones_brp(kappa, ctx.previa(pi0), 0.0, *u7)
            dab["costo"] = rc.costos(dab, kappa)
            for cj in ("TEP-test", "3W"):
                J7, J6, Jab = _J(d7, cj, pi0), _J(d6, cj, pi0), _J(dab, cj, pi0)
                filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, umbrales_P7=str(u7), umbrales_P6=str(u6),
                                  J_P7=J7, J_P7_sin_S_umbrales_P7=Jab, J_P6_umbrales_propios=J6,
                                  efecto_quitar_S=Jab / J7 - 1, efecto_reajustar_umbrales=J6 / Jab - 1,
                                  P6_mejor_que_P7=bool(J6 < J7)))
    t = pd.DataFrame(filas)
    t.to_csv(sal / "ablacion_S_vs_P6.csv", index=False)
    return t


# ==============================================================================
# 4. Error de especificación de kappa y pi0 (R2, R4.3)
# ==============================================================================
FACTORES = [(1.0, 1.0), (0.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0), (0.5, 0.5), (0.5, 2.0), (2.0, 0.5),
            (2.0, 2.0)]  # (factor sobre kappa, factor sobre las odds de pi0)


def parte_especificacion(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    """Cada política se ajusta en entrenamiento con (kappa_hat, pi0_hat) y se evalúa en prueba con los
    valores verdaderos (kappa, pi0). Arrepentimiento frente a la mejor política BIEN especificada."""
    cor = _corregidas(ctx)
    cache = {}

    def ajuste(q, kh, ph, k_true):
        clave = (q, kh, round(ph, 10))
        if clave not in cache:
            cache[clave] = (ctx.ajustar_brp(q, kh, ph)[1] if q in rc.OMEGA else ctx.ajustar_fija(q, kh, ph)[1])
        sel = cache[clave]
        if q in rc.OMEGA:
            d = ctx.decisiones_brp(kh, ctx.previa(ph), rc.OMEGA[q], *sel)
        else:
            d = ctx.dec_fijas[(ctx.dec_fijas.politica == q) & (ctx.dec_fijas.config == sel)].copy()
        d["costo"] = rc.costos(d, k_true)
        return d

    filas = []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            J_mejor = {cj: min(_J(cor[(kappa, pi0, q)], cj, pi0) for q in rc.POLITICAS) for cj in ("TEP-test", "3W")}
            for fk, fp in FACTORES:
                kh, ph = kappa * fk, rc.odds_escalado(pi0, fp)
                for q in rc.POLITICAS:
                    d = cor[(kappa, pi0, q)] if (fk, fp) == (1.0, 1.0) else ajuste(q, kh, ph, kappa)
                    for cj in ("TEP-test", "3W"):
                        J = _J(d, cj, pi0)
                        filas.append(dict(kappa=kappa, pi0=pi0, f_kappa=fk, f_odds_pi0=fp, politica=q, conjunto=cj,
                                          J=J, arrepentimiento=J / J_mejor[cj] - 1))
        print(f"    especificación: kappa = {kappa} listo")
    t = pd.DataFrame(filas)
    t.to_csv(sal / "error_especificacion_detalle.csv", index=False)
    res = (t.groupby(["conjunto", "politica", "f_kappa", "f_odds_pi0"]).arrepentimiento
           .agg(arrep_max="max", arrep_medio="mean").reset_index())
    res.to_csv(sal / "error_especificacion_resumen.csv", index=False)
    peor = (t[(t.f_kappa != 1.0) | (t.f_odds_pi0 != 1.0)].groupby(["conjunto", "politica"]).arrepentimiento
            .agg(arrep_max_cualquier_error="max", arrep_medio_cualquier_error="mean").reset_index())
    peor.to_csv(sal / "error_especificacion_peor_caso.csv", index=False)
    return res


# ==============================================================================
# 5. Monitor común (R4.5)
# ==============================================================================
def parte_monitor_comun(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    """P0, PR (reentrenar en cada alarma), P4, P5, P6 y P7 usan el mismo modelo estático, el mismo límite
    y las mismas alarmas: solo difiere la decisión. P1-P3 cambian además el monitor; su diferencia con P0
    (P2, P3 intervienen igual que P0) mide el efecto de la detección."""
    cor = _corregidas(ctx)
    comunes = ["P0", "PR", "P4", "P5", "P6", "P7"]
    filas, deteccion = [], []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            dPR = ctx.ajustar_fija("PR", kappa, pi0)[0]
            for cj in ("TEP-test", "3W"):
                Js = {q: _J(cor[(kappa, pi0, q)] if q != "PR" else dPR, cj, pi0) for q in comunes}
                Jm = min(Js.values())
                for q in comunes:
                    filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=q, J=Js[q],
                                      arrepentimiento=Js[q] / Jm - 1))
                g0 = cor[(kappa, pi0, "P0")]
                g0 = g0[g0.conjunto == cj]
                m0 = rc.metricas(g0, g0.costo.to_numpy(), pi0)
                for q in ("P2", "P3"):
                    g = cor[(kappa, pi0, q)]
                    g = g[g.conjunto == cj]
                    m = rc.metricas(g, g.costo.to_numpy(), pi0)
                    deteccion.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, politica=q, J=m["J"], J_P0=m0["J"],
                                          no_detectada=m["no_detectada"], no_detectada_P0=m0["no_detectada"],
                                          interv_falsa=m["interv_falsa"], interv_falsa_P0=m0["interv_falsa"]))
    t = pd.DataFrame(filas)
    t.to_csv(sal / "monitor_comun_detalle.csv", index=False)
    rob = (t.groupby(["conjunto", "politica"]).arrepentimiento.agg(arrep_max="max", arrep_medio="mean")
           .reset_index())
    gan = t.loc[t.groupby(["conjunto", "kappa", "pi0"]).J.idxmin()].groupby(["conjunto", "politica"]).size()
    rob["celdas_ganadas"] = [int(gan.get((c, q), 0)) for c, q in zip(rob.conjunto, rob.politica)]
    rob.to_csv(sal / "monitor_comun_robustez.csv", index=False)
    pd.DataFrame(deteccion).to_csv(sal / "efecto_deteccion_P2_P3.csv", index=False)
    return rob


# ==============================================================================
# 6. Resultados por tipo de episodio y cambios no vistos (R2.2, R2.3)
# ==============================================================================
def _tipo_cambio(E: pd.DataFrame) -> pd.Series:
    t = pd.Series("", index=E.index)
    der = E.clase == "deriva"
    t[der & E.modo_destino.notna()] = "mode transition"
    sp = der & E.modo_destino.isna() & (E.fuente == "TEP")
    t[sp & (E.t_rampa.fillna(-1) == 0)] = "set-point step"
    t[sp & (E.t_rampa.fillna(-1) > 0)] = "set-point ramp " + E.t_rampa.fillna(0).astype(int).astype(str) + " h"
    t[der & (E.fuente == "3W")] = "3W normal segments"
    t[E.clase == "falla"] = "fault " + E.subtipo
    return t


def parte_subtipos(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    cor = _corregidas(ctx)
    E = ctx.E
    tipo = _tipo_cambio(E)
    filas = []
    for (kappa, pi0) in ((rc.KAPPA_BASE, rc.PI0_BASE), (rc.KAPPA_SENS, rc.PI0_SENS)):
        for q in rc.POLITICAS:
            d = cor[(kappa, pi0, q)].merge(
                pd.DataFrame(dict(id=E.id, conjunto=E.conjunto, tipo=tipo)), on=["id", "conjunto"])
            for (cj, tp), g in d[d.conjunto.isin(["TEP-test", "3W"])].groupby(["conjunto", "tipo"]):
                filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, tipo=tp, politica=q, n=len(g),
                                  costo_medio=g.costo.mean(), intervenir=(g.accion == "I").mean(),
                                  reentrenar=(g.accion == "R").mean(), sin_alarma=(g.accion == "ninguna").mean()))
    t = pd.DataFrame(filas)
    t.to_csv(sal / "resultados_por_tipo.csv", index=False)
    # ¿Los cambios de prueba son de tipos no vistos en entrenamiento?
    Et = E.iloc[:ctx.n_base]
    tep = Et[(Et.fuente == "TEP") & (Et.clase == "deriva")]
    vistos = []
    for part, g in tep.groupby("particion"):
        vistos.append(dict(particion=part,
                           variables_setpoint=" ".join(str(int(v)) for v in sorted(g.setpoint.dropna().unique())),
                           modos_destino=" ".join(str(int(v)) for v in sorted(g.modo_destino.dropna().unique())),
                           duraciones_rampa_h=" ".join(f"{v:g}" for v in sorted(g.t_rampa.dropna().unique())),
                           episodios=len(g)))
    pd.DataFrame(vistos).to_csv(sal / "cambios_vistos_por_particion.csv", index=False)
    return t


# ==============================================================================
# 7. Supuestos del ruido (R2.4)
# ==============================================================================
def _residuos(z: np.ndarray, clase: str) -> np.ndarray:
    j = np.arange(1, len(z) + 1, dtype=float)
    if clase == "falla":
        A = np.column_stack([np.ones_like(j), j])
    else:
        mejores = []
        for tb in brp.GRILLA_TB_BASE:
            A_ = np.column_stack([np.ones_like(j), 1 - np.exp(-j / tb)])
            c, *_ = np.linalg.lstsq(A_, z, rcond=None)
            mejores.append((np.sum((z - A_ @ c) ** 2), A_))
        A = min(mejores, key=lambda a: a[0])[1]
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    return z - A @ c


def _bic_ar(e: np.ndarray, p: int) -> float:
    n = len(e)
    Y = e[p:]
    X = np.column_stack([e[p - k:n - k] for k in range(1, p + 1)])
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    s2 = max(np.mean((Y - X @ c) ** 2), 1e-12)
    return len(Y) * np.log(s2) + p * np.log(len(Y))


def _ljung_box(e: np.ndarray, h: int = 5) -> float:
    n = len(e)
    e = e - e.mean()
    den = np.dot(e, e)
    q = 0.0
    for k in range(1, h + 1):
        r = np.dot(e[k:], e[:-k]) / den
        q += r * r / (n - k)
    return float(1 - stats.chi2.cdf(n * (n + 2) * q, h))


def _simular(n_tray: int, pr: brp.Previas, ruido: str, rng: np.random.Generator, n: int = 20) -> tuple:
    j = np.arange(1, n + 1, dtype=float)
    rho = pr.rho

    def errores(sigma2):
        e = np.zeros(n)
        if ruido == "ar2":
            f2 = 0.3
            f1 = rho * (1 - f2)
            var_ar2 = (1 - f2) / ((1 + f2) * ((1 - f2) ** 2 - f1 ** 2))
            eta = rng.standard_normal(n + 50)
            x = np.zeros(n + 50)
            for t in range(2, n + 50):
                x[t] = f1 * x[t - 1] + f2 * x[t - 2] + eta[t]
            return x[50:] * np.sqrt(sigma2 / var_ar2)
        if ruido.startswith("t"):
            df = int(ruido[1:])
            eta = rng.standard_t(df, n) * np.sqrt((df - 2) / df)
        else:
            eta = rng.standard_normal(n)
        esc = np.ones(n)
        if ruido == "heterocedastico_creciente":
            esc = np.sqrt(0.5 + j / n)
            esc = esc / np.sqrt(np.mean(esc ** 2))
        if ruido == "heterocedastico_decreciente":     # lo que muestran los residuos reales
            esc = np.sqrt(1.5 - j / n)
            esc = esc / np.sqrt(np.mean(esc ** 2))
        e[0] = eta[0]
        for t in range(1, n):
            e[t] = rho * e[t - 1] + np.sqrt(1 - rho ** 2) * eta[t]
        return e * np.sqrt(sigma2) * esc

    F, D = [], []
    for _ in range(n_tray):
        alfa = 3.0 + rng.standard_normal()
        b = pr.m_beta + np.sqrt(pr.v_beta) * rng.standard_normal()
        F.append(alfa + b * j + errores(pr.sigma2_F))
        g = pr.m_gamma + np.sqrt(pr.v_gamma) * rng.standard_normal()
        tb = rng.choice(np.asarray(pr.grilla_tb))
        D.append(alfa + g * (1 - np.exp(-j / tb)) + errores(pr.sigma2_D))
    return F, D


def parte_ruido(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    """(a) Diagnóstico de los residuos de cada trayectoria (modelo de su propia clase): normalidad,
    orden autorregresivo, Ljung-Box y heterocedasticidad. (b) Simulación: se generan trayectorias con
    las previas calibradas y ruido gaussiano AR(1) (supuesto), t de Student, AR(2) o heterocedástico, y
    se mide la discriminación (AUC) y el Brier de la evidencia temporal calculada con el modelo supuesto."""
    E = ctx.E.iloc[:ctx.n_base]
    filas, pooled = [], {"falla": [], "deriva": []}
    for (cj, cl), g in E[E.tau0 >= 0].groupby(["conjunto", "clase"]):
        if cj not in ("TEP-train", "TEP-test", "3W"):
            continue
        sw, lb, ar2, hetero = [], [], [], []
        for i in g.id:
            z = np.asarray(ctx.tray[i]["z"], float)
            if len(z) < 12:
                continue
            e = _residuos(z, cl)
            s = e.std(ddof=2)
            if s < 1e-9:
                continue
            pooled[cl].append(e / s)
            sw.append(stats.shapiro(e).pvalue)
            rho_m = ctx.rho.get("3W" if cj == "3W" else "TEP", 0.0)
            lb.append(_ljung_box(e[1:] - rho_m * e[:-1]))     # ¿basta el AR(1) del modelo?
            ar2.append(_bic_ar(e, 2) < _bic_ar(e, 1))
            h = len(e) // 2
            hetero.append(np.var(e[h:]) / max(np.var(e[:h]), 1e-12))
        if not sw:
            continue
        filas.append(dict(conjunto=cj, clase=cl, trayectorias=len(sw),
                          frac_shapiro_rechaza_5pct=float(np.mean(np.asarray(sw) < 0.05)),
                          frac_ljungbox_tras_AR1_rechaza_5pct=float(np.mean(np.asarray(lb) < 0.05)),
                          frac_prefiere_AR2_por_BIC=float(np.mean(ar2)),
                          mediana_var2mitad_sobre_var1mitad=float(np.median(hetero))))
    diag = pd.DataFrame(filas)
    diag.to_csv(sal / "ruido_diagnostico_residuos.csv", index=False)
    resumen = []
    for cl, lst in pooled.items():
        if lst:
            x = np.concatenate(lst)
            resumen.append(dict(clase=cl, n=len(x), asimetria=float(stats.skew(x)),
                                curtosis_exceso=float(stats.kurtosis(x))))
    pd.DataFrame(resumen).to_csv(sal / "ruido_residuos_agregados.csv", index=False)
    plt = _fig()
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for ax, cl in zip(axs, ("falla", "deriva")):
        if pooled[cl]:
            x = np.sort(np.concatenate(pooled[cl]))
            q = stats.norm.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
            ax.plot(q, x, ".", markersize=1.5, color="#3987e5")
            ax.plot([-4, 4], [-4, 4], ":", color="#8a8984")
            ax.set_title({"falla": "Fault trajectories", "deriva": "Legitimate changes"}[cl], loc="left", fontsize=8.5)
            ax.set_xlabel("Normal quantile")
    axs[0].set_ylabel("Standardised residual")
    _guardar(fig, sal / "fig_qq_residuos")
    plt.close(fig)

    # (b) simulación
    rng = np.random.default_rng(SEMILLA)
    cond = ctx.ajustes[0]
    pr = brp.replace(ctx.previas, rho=ctx.rho.get("TEP", 0.0))
    fun = brp_v2.trayectoria_log_bf_condicional if cond else brp.trayectoria_log_bf
    sim = []
    for ruido in ("gaussiano", "t5", "t3", "ar2", "heterocedastico_creciente", "heterocedastico_decreciente"):
        F, D = _simular(1000, pr, ruido, rng)
        lF = np.array([fun(z, pr)[0] for z in F])
        lD = np.array([fun(z, pr)[0] for z in D])
        fila = dict(ruido=ruido)
        for n in (5, 10, 20):
            fila[f"auc_n{n}"] = rc.auc(lF[:, n - 1], lD[:, n - 1])
            p = 1 / (1 + np.exp(-np.concatenate([lF[:, n - 1], lD[:, n - 1]])))
            y = np.r_[np.ones(len(lF)), np.zeros(len(lD))]
            fila[f"brier_n{n}_pi0.5"] = float(np.mean((p - y) ** 2))
        sim.append(fila)
        print(f"    ruido {ruido}: listo")
    sim = pd.DataFrame(sim)
    sim.to_csv(sal / "ruido_sensibilidad_simulacion.csv", index=False)
    return diag


# ==============================================================================
# 8. BRP-T frente a BRP-TS tras el reescalado (R3.5)
# ==============================================================================
def parte_reescalado(ctx: rc.Contexto, sal: Path) -> pd.DataFrame:
    cor = _corregidas(ctx)
    filas = []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            prior = ctx.previa(pi0)
            for q, omega in rc.OMEGA.items():
                d = cor[(kappa, pi0, q)]
                a = d[d.conjunto == "3W"].reset_index(drop=True)
                b = d[d.conjunto == "3W-recal"].reset_index(drop=True)
                okA, okB = a.n_dec >= 0, b.n_dec >= 0
                fila = dict(kappa=kappa, pi0=pi0, politica=q,
                            frac_en_alarma_3W=float((a.n_dec[okA] == 0).mean()),
                            frac_en_alarma_recal=float((b.n_dec[okB] == 0).mean()),
                            espera_media_3W=float(a.n_dec[okA].mean()), espera_media_recal=float(b.n_dec[okB].mean()),
                            decisiones_cambiadas=float(np.mean(a.accion.to_numpy() != b.accion.to_numpy())),
                            J_3W=_J(d, "3W", pi0), J_recal=_J(d, "3W-recal", pi0))
                if omega > 0:
                    # ¿cuántas decisiones en la alarma las fija S (sin S la decisión en n=0 sería otra o esperaría)?
                    lS3 = ctx.lS[(ctx.E.conjunto == "3W-recal").to_numpy()]
                    en0 = okB & (b.n_dec == 0)
                    lps = brp.logit(1 / (1 + kappa))
                    sin_S = brp.logit(prior) - lps
                    fila["frac_decisiones_en_alarma_fijadas_por_S"] = float(
                        np.mean(np.sign(sin_S + lS3[en0.to_numpy()]) != np.sign(sin_S))) if en0.any() else np.nan
                filas.append(fila)
    t = pd.DataFrame(filas)
    t.to_csv(sal / "reescalado_BRP_T_vs_TS.csv", index=False)
    return t


# ==============================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="V4_corregida", choices=list(rc.VERSIONES))
    p.add_argument("--partes", nargs="+", default=PARTES, choices=PARTES)
    args = p.parse_args()
    t0 = time.time()
    sal = rc.DIR_REVISION / "pt2" / args.version
    sal.mkdir(parents=True, exist_ok=True)
    print(f"PT2, versión {args.version}. Cargando y calibrando...")
    ctx = rc.cargar(args.version)
    print(f"  d_F = {ctx.d_F:.4f}, d_D = {ctx.d_D:.4f} ({time.time() - t0:.0f} s)")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    for parte in args.partes:
        print(f"\n=== {parte} ===")
        t = globals()[f"parte_{parte}"](ctx, sal)
        if parte == "calibracion":
            print(t[(t.pi0 == 0.2)].round(4).to_string(index=False))
        elif parte == "espera":
            print(t[t.conjunto == "TEP-test"].sort_values("ambiguedad")
                  [["kappa", "pi0", "ambiguedad", "politica", "J_secuencial", "J_en_alarma", "ahorro_por_esperar",
                    "espera_media_bloques", "frac_decide_en_alarma"]].round(4).to_string(index=False))
        elif parte == "ablacion":
            print(t[t.conjunto == "TEP-test"][["kappa", "pi0", "J_P7", "J_P7_sin_S_umbrales_P7", "J_P6_umbrales_propios",
                                              "efecto_quitar_S", "efecto_reajustar_umbrales", "P6_mejor_que_P7"]]
                  .round(4).to_string(index=False))
        elif parte == "especificacion":
            print(t[t.conjunto == "TEP-test"].pivot_table(index="politica", columns=["f_kappa", "f_odds_pi0"],
                                                          values="arrep_max").round(3).to_string())
            pc = pd.read_csv(sal / "error_especificacion_peor_caso.csv")
            print(pc.round(3).to_string(index=False))
        elif parte == "monitor_comun":
            print(t.round(4).to_string(index=False))
        elif parte == "subtipos":
            print(t[t.politica.isin(["P0", "P4", "P5", "P6", "P7"]) & (t.kappa == rc.KAPPA_SENS)
                    & (t.pi0 == rc.PI0_SENS)].round(3).to_string(index=False))
            print(pd.read_csv(sal / "cambios_vistos_por_particion.csv").to_string(index=False))
        elif parte == "ruido":
            print(t.round(3).to_string(index=False))
            print(pd.read_csv(sal / "ruido_residuos_agregados.csv").round(3).to_string(index=False))
            print(pd.read_csv(sal / "ruido_sensibilidad_simulacion.csv").round(3).to_string(index=False))
        elif parte == "reescalado":
            print(t.groupby("politica")[["frac_en_alarma_3W", "frac_en_alarma_recal", "espera_media_3W",
                                         "espera_media_recal", "decisiones_cambiadas"]].mean().round(3).to_string())
            print(t[(t.kappa == 10) & (t.pi0.isin([0.1, 0.2]))].round(3).to_string(index=False))
        print(f"  ({time.time() - t0:.0f} s)")
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
