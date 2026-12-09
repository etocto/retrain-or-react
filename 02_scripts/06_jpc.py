"""Paso 6 — Material para la versión del Journal of Process Control (doble columna).

Lee las salidas de 04_politicas.py y 05_evaluar.py y produce, en
04_manuscrito/jpc/tablas y 04_manuscrito/jpc/figuras:

  0. AUC del 3W con intervalo bootstrap por pozo -> auc_3w_bootstrap_pozos.csv
     y cifras descriptivas citadas en el texto   -> diagnosticos_texto.csv
  1. Incertidumbre de los hiperparámetros calibrados por Bayes empírico
     (bootstrap estratificado por clase sobre las trayectorias de entrenamiento
     del TEP; para rho, sobre los episodios del TEP): estimación, error estándar
     e intervalo percentil al 95 %  -> tab_parametros.tex, parametros_bootstrap.csv
  2. Tablas compactas para doble columna:
       tab_auc.tex, tab_base.tex, tab_robustez.tex, tab_sensibilidad.tex
  3. Figuras al ancho de una columna (mapa, ganancia vs ambigüedad) y a dos
     columnas (trayectorias de p_n), en PDF.

No recalcula la simulación ni la calibración: solo reutiliza sus resultados.
Tarda menos de un minuto.

Uso:
    python 02_scripts/06_jpc.py
    python 02_scripts/06_jpc.py --B 5000
"""
from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import brp  # noqa: E402

pol = importlib.import_module("04_politicas")
ev = importlib.import_module("05_evaluar")

DIR_JPC = cfg.RAIZ / "04_manuscrito" / "jpc"
SEMILLA = 2026
ANCHO_COL, ANCHO_PAG = 3.39, 7.0      # pulgadas (cas-dc)
POLITICAS, NOMBRES = ev.POLITICAS, ev.NOMBRES
NOMBRE_CORTO = {"P0": "Static", "P1": "Always adapt", "P2": "Recursive (freeze)", "P3": "MWPCA",
                "P4": "ADWIN retrain", "P5": "Contribution $S$", "P6": "BRP-T", "P7": "BRP-TS"}


# ==============================================================================
# 1. Incertidumbre de los hiperparámetros
# ==============================================================================
def ajustes_por_trayectoria(zF: list[np.ndarray], zD: list[np.ndarray], min_bloques: int = 4):
    """Ajusta una vez cada trayectoria (lo mismo que brp.calibrar_previas) para
    que el bootstrap solo remuestree resultados."""
    F, D = [], []
    for z in zF:
        if len(z) < min_bloques:
            continue
        j = np.arange(1, len(z) + 1, dtype=float)
        b, src = brp._ajuste_mco(z, j)
        F.append((b, src / (len(z) - 2)))
    for z in zD:
        if len(z) < min_bloques:
            continue
        j = np.arange(1, len(z) + 1, dtype=float)
        (g, src), tb = min(((brp._ajuste_mco(z, 1 - np.exp(-j / tb)), tb) for tb in brp.GRILLA_TB_BASE),
                           key=lambda a: a[0][1])
        D.append((g, src / (len(z) - 2), tb))
    return np.array(F), np.array(D)


def estadisticos(F: np.ndarray, D: np.ndarray) -> dict:
    return {"m_beta": F[:, 0].mean(), "v_beta": F[:, 0].var(), "m_gamma": D[:, 0].mean(),
            "v_gamma": D[:, 0].var(), "sigma2_F": np.median(F[:, 1]), "sigma2_D": np.median(D[:, 1]),
            "ratio": np.median(F[:, 1]) / np.median(D[:, 1])}


def bootstrap_parametros(meta: pd.DataFrame, tray: dict, B: int) -> pd.DataFrame:
    E = meta[(meta.fuente == "TEP") & (meta.particion == "train") & (meta.clase != "normal")]
    z = {i: np.asarray(tray[i]["z"], float) for i in E.id}
    F, D = ajustes_por_trayectoria([z[i] for i in E.id[E.clase == "falla"]],
                                   [z[i] for i in E.id[E.clase == "deriva"]])
    rho_ep = meta[meta.fuente == "TEP"].rho_bloques.dropna().to_numpy()
    base = estadisticos(F, D)
    base["rho"] = float(np.median(rho_ep))
    rng = np.random.default_rng(SEMILLA)
    muestras = []
    for _ in range(B):
        s = estadisticos(F[rng.integers(0, len(F), len(F))], D[rng.integers(0, len(D), len(D))])
        s["rho"] = float(np.median(rho_ep[rng.integers(0, len(rho_ep), len(rho_ep))]))
        muestras.append(s)
    m = pd.DataFrame(muestras)
    filas = []
    for k, v in base.items():
        filas.append(dict(parametro=k, estimacion=v, ee=m[k].std(ddof=1),
                          ic_inf=m[k].quantile(0.025), ic_sup=m[k].quantile(0.975),
                          n_F=len(F), n_D=len(D), n_rho=len(rho_ep), B=B))
    return pd.DataFrame(filas)


def auc_3w_bootstrap(meta: pd.DataFrame, tray: dict, B: int) -> pd.DataFrame:
    """AUC falla vs deriva en el 3W (sin reajuste) con intervalo bootstrap por POZO.

    La unidad de remuestreo es el pozo, no el episodio: los episodios de un mismo
    pozo no son independientes y el brazo de deriva tiene solo 3 pozos, así que el
    intervalo refleja honestamente el poder limitado de la prueba. Se remuestrean
    por separado los pozos con fallas y los pozos con derivas (estratificado)."""
    from scipy.stats import mannwhitneyu
    z = lambda i: np.asarray(tray[i]["z"], float)  # noqa: E731
    rho = meta.groupby("fuente").rho_bloques.median().clip(0, 0.9).fillna(0)
    tr = meta[(meta.fuente == "TEP") & (meta.particion == "train") & (meta.clase != "normal")]
    pr = brp.calibrar_previas([z(i) for i in tr.id[tr.clase == "falla"]],
                              [z(i) for i in tr.id[tr.clase == "deriva"]], rho=float(rho["TEP"]))
    pr3 = brp.replace(pr, rho=float(rho["3W"]))
    E = meta[(meta.fuente == "3W") & (meta.clase != "normal") & (meta.tau0 >= 0)].copy()
    lbf = {i: brp.trayectoria_log_bf(z(i), pr3)[0] for i in E.id}
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for n in (5, 10, 20):
        v = pd.Series({i: (l[n - 1] if len(l) >= n else np.nan) for i, l in lbf.items()})
        d = E.assign(v=E.id.map(v)).dropna(subset=["v"])
        F, D = d[d.clase == "falla"], d[d.clase == "deriva"]

        def auc(f, dd):
            return mannwhitneyu(f, dd).statistic / (len(f) * len(dd))
        punto = auc(F.v, D.v)
        pf, pdr = F.pozo.unique(), D.pozo.unique()
        gF, gD = {w: F.v[F.pozo == w].to_numpy() for w in pf}, {w: D.v[D.pozo == w].to_numpy() for w in pdr}
        bs = []
        for _ in range(B):
            f = np.concatenate([gF[w] for w in rng.choice(pf, len(pf))])
            dd = np.concatenate([gD[w] for w in rng.choice(pdr, len(pdr))])
            bs.append(auc(f, dd))
        filas.append(dict(n=n, auc=punto, ic_inf=np.quantile(bs, 0.025), ic_sup=np.quantile(bs, 0.975),
                          n_falla=len(F), n_deriva=len(D), pozos_falla=len(pf), pozos_deriva=len(pdr), B=B))
    return pd.DataFrame(filas)


def diagnosticos_texto(meta: pd.DataFrame, tray: dict) -> pd.DataFrame:
    """Cifras descriptivas citadas en el texto que no salen de 05_evaluar.py:
    (a) exceso del límite g*chi2_h (Box) en datos normales del TEP;
    (b) fracción de episodios de cambio legítimo del TEP sin N_min bloques posteriores
        a la transición dentro del horizonte;
    (c) factores de reescalado sin etiquetas del 3W (dejando pozos fuera)."""
    import joblib
    import monitoreo as mo
    filas = []
    # (a) límite de Box frente al límite por validación cruzada
    eps = joblib.load(cfg.DIR_PROCESADOS / "episodios" / "episodios_tep.joblib")
    exc = []
    for e in eps:
        X = np.asarray(e["X"], float)
        fin = int(e["fin_entreno"])
        hasta = len(X) if e["clase"] == "normal" else int(e["inicio"])
        if hasta <= fin:
            continue
        mod = mo.ModeloPCA.ajustar(X[:fin])
        exc.append(float(np.mean(mod.spe(X[fin:hasta]) > mod.limite_box)))
    exc = np.array(exc)
    filas += [dict(cifra="exceso_limite_box_TEP_media", valor=exc.mean()),
              dict(cifra="exceso_limite_box_TEP_p25", valor=np.quantile(exc, 0.25)),
              dict(cifra="exceso_limite_box_TEP_mediana", valor=np.median(exc)),
              dict(cifra="exceso_limite_box_TEP_p75", valor=np.quantile(exc, 0.75)),
              dict(cifra="exceso_limite_cv_TEP_media", valor=meta[meta.fuente == "TEP"].frac_excede_pre.mean())]
    # (b) transición no terminada dentro del horizonte
    z = lambda i: np.asarray(tray[i]["z"], float)  # noqa: E731
    rho = meta.groupby("fuente").rho_bloques.median().clip(0, 0.9).fillna(0)
    tr = meta[(meta.fuente == "TEP") & (meta.particion == "train") & (meta.clase != "normal")]
    pr = brp.calibrar_previas([z(i) for i in tr.id[tr.clase == "falla"]],
                              [z(i) for i in tr.id[tr.clase == "deriva"]], rho=float(rho["TEP"]))
    D = meta[(meta.fuente == "TEP") & (meta.clase == "deriva") & (meta.tau0 >= 0)]
    sin_datos, es_test = [], []
    for i, part in zip(D.id, D.particion):
        zz = z(i)
        if len(zz) == 0:
            continue
        _, js = brp.trayectoria_log_bf(zz, pr)
        sin_datos.append((len(zz) - js[-1]) < ev.N_MIN_BLOQUES)
        es_test.append(part == "test")
    sin_datos, es_test = np.array(sin_datos), np.array(es_test)
    filas += [dict(cifra="TEP_cambios_sin_Nmin_post_transicion_en_horizonte", valor=float(sin_datos.mean())),
              dict(cifra="TEP_cambios_con_alarma_evaluados", valor=len(sin_datos)),
              dict(cifra="TEP_test_cambios_sin_Nmin", valor=float(sin_datos[es_test].mean()) if es_test.any() else np.nan),
              dict(cifra="TEP_test_cambios_con_alarma", valor=int(es_test.sum()))]
    # (c) factores de reescalado del 3W
    E = meta[meta.clase != "normal"]
    s2_tep = brp.escala_residual([z(i) for i in E.id[(E.fuente == "TEP") & (E.particion == "train")]])
    E3 = E[E.fuente == "3W"]
    fac = []
    for k in sorted(E3.pliegue.dropna().unique()):
        fac.append(brp.escala_residual([z(i) for i in E3.id[E3.pliegue != k]]) / s2_tep)
    filas += [dict(cifra="3W_factor_reescalado_min", valor=min(fac)), dict(cifra="3W_factor_reescalado_max", valor=max(fac)),
              dict(cifra="3W_varianza_menor_veces_min", valor=1 / max(fac)),
              dict(cifra="3W_varianza_menor_veces_max", valor=1 / min(fac))]
    return pd.DataFrame(filas)


# ==============================================================================
# 2. Tablas
# ==============================================================================
def _pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def _num(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def escribir(ruta: Path, lineas: list[str]) -> None:
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


def tabla_parametros(par: pd.DataFrame, sal: Path) -> None:
    etiquetas = {"m_beta": r"Mean of $\beta$ (s.d./block)", "v_beta": r"Variance of $\beta$",
                 "m_gamma": r"Mean of $\gamma$ (s.d.)", "v_gamma": r"Variance of $\gamma$",
                 "sigma2_F": r"Residual variance $\sigma^2_\mathcal{F}$", "sigma2_D": r"Residual variance $\sigma^2_\mathcal{D}$",
                 "ratio": r"Ratio $\sigma^2_\mathcal{F}/\sigma^2_\mathcal{D}$", "rho": r"AR(1) coefficient $\rho$"}
    p = par.set_index("parametro")
    L = [r"\begin{table}[t]", r"\caption{Hyperparameters calibrated on the training partition (empirical Bayes), "
         rf"with bootstrap standard errors (SE) and 95\% percentile intervals ($B={int(p.B.iloc[0])}$; "
         rf"{int(p.n_F.iloc[0])} fault and {int(p.n_D.iloc[0])} legitimate-change trajectories; $\rho$ over the "
         rf"normal reference windows of {int(p.n_rho.iloc[0])} Tennessee Eastman episodes, no labels used).}}\label{{tab:params}}",
         r"\footnotesize", r"\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule",
         r"Parameter & Estimate & SE & 95\% interval \\", r"\midrule"]
    for k, et in etiquetas.items():
        r = p.loc[k]
        d = 3 if abs(r.estimacion) < 1 else 2
        L.append(f"{et} & {_num(r.estimacion, d)} & {_num(r.ee, d)} & [{_num(r.ic_inf, d)}, {_num(r.ic_sup, d)}] \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    escribir(sal / "tab_parametros.tex", L)


def tabla_auc(auc: pd.DataFrame, sal: Path) -> None:
    nom = {"abrupta": "Abrupt", "gradual": "Progressive", "valvula": "Sticking valve"}
    L = [r"\begin{table}[t]", r"\caption{Discrimination between faults and legitimate changes (AUC). Temporal "
         r"evidence $\log\mathrm{BF}_n$ after $n$ blocks, the same evidence with a common residual variance "
         r"after 10 blocks (ablation), and spatial evidence $S$. Out-of-sample; 3W without re-tuning.}\label{tab:auc}",
         r"\footnotesize", r"\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}llrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Temporal, $n=$} & Common & \\", r"\cmidrule(lr){3-5}",
         r"Data & Fault type & 5 & 10 & 20 & $n{=}10$ & $S$ \\", r"\midrule"]
    for _, r in auc.iterrows():
        cj = "TEP" if r.conjunto.startswith("TEP") else "3W"
        L.append(f"{cj} & {nom[r.falla]} & {_num(r.auc_T_n5)} & {_num(r.auc_T_n10)} & {_num(r.auc_T_n20)} & "
                 f"{_num(r.auc_T_n10_varcomun)} & {_num(r.auc_S)} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    escribir(sal / "tab_auc.tex", L)


def tabla_base(res: pd.DataFrame, sal: Path) -> None:
    b = res[(res.kappa == ev.KAPPA_BASE) & (res.pi0 == ev.PI0_BASE)]
    t, w = b[b.conjunto == "TEP-test"].set_index("politica"), b[b.conjunto == "3W"].set_index("politica")
    L = [r"\begin{table*}[t]", rf"\caption{{Behaviour of each policy at $\kappa={ev.KAPPA_BASE}$, "
         rf"$\pi_0={ev.PI0_BASE}$ (\%). Masking: faults retrained on; undetected: faults never signalled; "
         r"false interventions: legitimate changes intervened on. In this cell $\pi_0$ lies well above $p^\ast$ ($\logit\pi_0-\logit p^\ast=0.92$), so both BRP "
         r"variants act at the alarm.}\label{tab:base}",
         r"\footnotesize", r"\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Tennessee Eastman, test} & \multicolumn{4}{c}{3W wells (transfer)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Policy & Masked & Undetected & False interv. & $J$ & Masked & Undetected & False interv. & $J$ \\",
         r"\midrule"]
    for q in POLITICAS:
        L.append(f"{q} {NOMBRE_CORTO[q]} & {_pct(t.enmascaramiento[q])} & {_pct(t.no_detectada[q])} & "
                 f"{_pct(t.interv_falsa[q])} & {_num(t.J[q])} & {_pct(w.enmascaramiento[q])} & "
                 f"{_pct(w.no_detectada[q])} & {_pct(w.interv_falsa[q])} & {_num(w.J[q])} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
    escribir(sal / "tab_base.tex", L)


def tabla_robustez(rob: pd.DataFrame, seta: pd.DataFrame, sal: Path) -> None:
    r = rob.pivot(index="politica", columns="conjunto", values=["arrep_max", "arrep_medio", "celdas_ganadas"])
    e = seta.pivot(index="politica", columns="eta", values="arrep_max")
    L = [r"\begin{table*}[t]", r"\caption{Robustness over the 35 cells of the map $\kappa\times\pi_0$: maximum "
         r"and mean regret relative to the best policy of each cell (\%), and cells in which each policy is best. "
         r"$\eta$: cost of waiting for a signalled fault relative to an undetected one (all policies re-calibrated). "
         r"3W: transfer without re-tuning; recal.: label-free rescaling of the residual variances "
         r"(\cref{sec:portability}).}\label{tab:robustness}",
         r"\footnotesize", r"\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{Tennessee Eastman, test} & \multicolumn{3}{c}{3W wells} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
         r" & \multicolumn{3}{c}{$\eta=1$ (base)} & $\eta=0.5$ & $\eta=0.25$ & & & recal. \\",
         r"\cmidrule(lr){2-4}",
         r"Policy & Max & Mean & Won & Max & Max & Max & Mean & Max \\", r"\midrule"]
    for q in POLITICAS:
        L.append(f"{q} {NOMBRE_CORTO[q]} & {_pct(r.loc[q, ('arrep_max', 'TEP-test')])} & "
                 f"{_pct(r.loc[q, ('arrep_medio', 'TEP-test')])} & {int(r.loc[q, ('celdas_ganadas', 'TEP-test')])} & "
                 f"{_pct(e.loc[q, 0.5])} & {_pct(e.loc[q, 0.25])} & {_pct(r.loc[q, ('arrep_max', '3W')])} & "
                 f"{_pct(r.loc[q, ('arrep_medio', '3W')])} & {_pct(r.loc[q, ('arrep_max', '3W-recal')])} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
    escribir(sal / "tab_robustez.tex", L)


def tabla_sensibilidad(sens: pd.DataFrame, sal: Path) -> None:
    L = [r"\begin{table}[t]", rf"\caption{{Sensitivity of BRP-TS to its hyperparameters and ablations "
         rf"(TEP test, $\kappa={ev.KAPPA_SENS}$, $\pi_0={ev.PI0_SENS}$, thresholds fixed).}}\label{{tab:sensitivity}}",
         r"\footnotesize", r"\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule",
         r"Variant & $J$ & $\Delta J$ (\%) & Changed (\%) \\", r"\midrule"]
    for _, s in sens.iterrows():
        nombre = re.sub(r" x(\d)", r" $\\times$\1", str(s.variante).replace("%", r"\%"))
        L.append(f"{nombre} & {s.J:.3f} & {s.cambio_J_pct:+.1f} & {100 * s.decisiones_cambiadas:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    escribir(sal / "tab_sensibilidad.tex", L)


# ==============================================================================
# 3. Figuras
# ==============================================================================
def estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#2b2b29",
                         "xtick.color": "#5c5b56", "ytick.color": "#5c5b56", "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": 0.5, "legend.frameon": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def figura_mapa(mapa: pd.DataFrame, sal: Path) -> None:
    plt = estilo()
    from matplotlib.colors import LinearSegmentedColormap
    piv = mapa.pivot(index="kappa", columns="pi0", values="arrep_P7") * 100
    best = mapa.pivot(index="kappa", columns="pi0", values="mejor")
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.7))
    cmap = LinearSegmentedColormap.from_list("azul", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    vmax = max(1.0, float(np.nanmax(piv.to_numpy())))
    im = ax.imshow(piv.to_numpy(), cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [str(i) for i in piv.index])
    ax.set_xlabel(r"Base rate of faults $\pi_0$")
    ax.set_ylabel(r"Cost ratio $\kappa$")
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{best.iat[i, j]}\n{v:.0f}%", ha="center", va="center", fontsize=5.8,
                    color="white" if v > 0.55 * vmax else "#2b2b29")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Regret of BRP-TS (%)")
    fig.savefig(sal / "fig_mapa.pdf")
    plt.close(fig)


def figura_ambiguedad(amb: pd.DataFrame, sal: Path) -> None:
    plt = estilo()
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.3))
    ax.axhline(0, color="#8a8984", linewidth=0.8)
    ax.axvline(0, color="#8a8984", linewidth=0.8, linestyle=":")
    for q in ("P6", "P7"):
        ax.scatter(amb.ambiguedad, amb[f"ganancia_{q}"] * 100, s=34 if q == "P7" else 18, color=ev.COLORES[q],
                   marker=ev.MARCAS[q], edgecolor="white", linewidth=0.4, label=f"{q} {NOMBRES[q]}", zorder=3)
    ax.set_xlabel(r"Prior ambiguity $\mathrm{logit}\,\pi_0-\mathrm{logit}\,p^\ast$")
    ax.set_ylabel("Cost reduction vs best\nbenchmark (%)")
    ax.text(0.01, 0.97, "prior favours\nretraining", transform=ax.transAxes, fontsize=6, color="#5c5b56", va="top")
    ax.text(0.99, 0.97, "prior favours\nintervening", transform=ax.transAxes, fontsize=6, color="#5c5b56",
            va="top", ha="right")
    ax.legend(loc="lower right")
    fig.savefig(sal / "fig_ambiguedad.pdf")
    plt.close(fig)


def figura_trayectorias(meta: pd.DataFrame, tray: dict, sal: Path) -> None:
    plt = estilo()
    E = meta[(meta.fuente == "TEP") & (meta.clase != "normal")]
    tr = E[E.particion == "train"]
    z = lambda i: np.asarray(tray[i]["z"], float)  # noqa: E731
    rho = float(np.clip(meta[meta.fuente == "TEP"].rho_bloques.median(), 0, 0.9))
    pr = brp.calibrar_previas([z(i) for i in tr.id[tr.clase == "falla"]], [z(i) for i in tr.id[tr.clase == "deriva"]],
                              rho=rho)
    te = E[(E.particion == "test") & (E.tau0 >= 0)]
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO_PAG, 2.0), sharey=True)
    for ax, (clase, color, titulo) in zip(axs, (("falla", "#e34948", "Progressive fault (IDV13)"),
                                               ("deriva", "#2a78d6", "Legitimate change (ramped set-point)"))):
        sel = te[(te.clase == clase) & (te.subtipo == "gradual")].id.tolist()[:25]
        for i in sel:
            lbf, _ = brp.trayectoria_log_bf(z(i), pr)
            lo = brp.logit(ev.PI0_BASE) + np.concatenate([[0.0], lbf])
            ax.plot(np.arange(len(lo)), 1 / (1 + np.exp(-lo)), color=color, alpha=0.35, linewidth=0.8)
        ps = 1 / (1 + ev.KAPPA_BASE)
        ax.axhline(ps, color="#5c5b56", linewidth=0.8, linestyle="--")
        ax.text(20, ps + 0.04, rf"$p^\ast$ ($\kappa={ev.KAPPA_BASE}$)", fontsize=6, color="#5c5b56", ha="right")
        ax.set_title(titulo, loc="left")
        ax.set_xlabel("Blocks after the alarm")
    axs[0].set_ylabel(r"$\Pr(\mathcal{F}\mid$trajectory$)$")
    fig.savefig(sal / "fig_trayectorias.pdf")
    plt.close(fig)


# ==============================================================================
def main() -> None:
    import joblib
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--B", type=int, default=2000, help="réplicas bootstrap")
    args = p.parse_args()
    ent4, ent5 = pol.DIR_SALIDA, ev.DIR_SALIDA
    meta = pd.read_csv(ent4 / "episodios_meta.csv")
    tray = joblib.load(ent4 / "trayectorias.joblib")
    tab, fig = DIR_JPC / "tablas", DIR_JPC / "figuras"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    par = bootstrap_parametros(meta, tray, args.B)
    par.to_csv(ent5 / "parametros_bootstrap.csv", index=False)
    print("Hiperparámetros (bootstrap):")
    print(par[["parametro", "estimacion", "ee", "ic_inf", "ic_sup"]].round(4).to_string(index=False))

    a3 = auc_3w_bootstrap(meta, tray, args.B)
    a3.to_csv(ent5 / "auc_3w_bootstrap_pozos.csv", index=False)
    print("\nAUC 3W con intervalo bootstrap por pozo:")
    print(a3.round(3).to_string(index=False))

    dg = diagnosticos_texto(meta, tray)
    dg.to_csv(ent5 / "diagnosticos_texto.csv", index=False)
    print("\nCifras descriptivas del texto:")
    print(dg.round(4).to_string(index=False))

    tabla_parametros(par, tab)
    tabla_auc(pd.read_csv(ent5 / "auc_evidencia.csv"), tab)
    res = pd.read_csv(ent5 / "resultados_por_celda.csv")
    tabla_base(res, tab)
    tabla_robustez(pd.read_csv(ent5 / "robustez.csv"), pd.read_csv(ent5 / "sensibilidad_eta.csv"), tab)
    tabla_sensibilidad(pd.read_csv(ent5 / "sensibilidad_previas_P7.csv"), tab)
    figura_mapa(pd.read_csv(ent5 / "mapa_sensibilidad_TEP_test.csv"), fig)
    figura_ambiguedad(pd.read_csv(ent5 / "ganancia_vs_ambiguedad.csv"), fig)
    figura_trayectorias(meta, tray, fig)
    print(f"\nListo. Tablas en {tab} y figuras en {fig}")


if __name__ == "__main__":
    main()
