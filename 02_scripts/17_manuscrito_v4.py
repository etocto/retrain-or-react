"""Revisión JPC — tablas y figuras del manuscrito revisado (versión corregida V4).

Regenera, con la versión adoptada en la revisión (V4_corregida: factor de Bayes condicional en z_1,
previa en la alarma y regla de empate estricta), todas las tablas y figuras del texto principal y del
material suplementario. Lo que ya calcularon los scripts 07-16 se lee de sus CSV; lo que solo existía
con la versión enviada (V0) se recalcula aquí:
  - AUC de la evidencia (temporal V4, ablación de varianza común, espacial S)
  - bootstrap por pozos del AUC en el 3W (remuestreo estratificado de pozos)
  - sensibilidad del BRP-TS a sus hiperparámetros (celda ambigua)
  - robustez con eta = 0.5 y 0.25 frente a TODAS las políticas (re-ajustadas para cada eta)
  - figuras de trayectorias, mapa y ganancia frente a la ambigüedad (con la previa en la alarma)

Uso:
    python 02_scripts/17_manuscrito_v4.py
Salidas: 04_manuscrito_revision/{tablas,figuras}/ y 03_resultados/05_revision/v4_manuscrito/*.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brp  # noqa: E402
import brp_v2  # noqa: E402
import revision_comun as rc  # noqa: E402

REV = rc.DIR_REVISION
SAL_CSV = REV / "v4_manuscrito"
MAN = rc.RAIZ / "04_manuscrito_revision"
TAB, FIG = MAN / "tablas", MAN / "figuras"
B_BOOT = 2000
SEMILLA = 2026
NOMBRE = {"P0": "P0 Static", "P1": "P1 Always adapt", "P2": "P2 Recursive (freeze)", "P3": "P3 MWPCA",
          "P4": "P4 ADWIN retrain", "P5": "P5 Contribution $S$", "P6": "P6 BRP-T", "P7": "P7 BRP-TS",
          "PR": "PR Retrain on alarm", "P6-PD": "P6-DP BRP-T, derived thresholds",
          "P7-PD": "P7-DP BRP-TS, derived thresholds"}
SUBT = {"abrupta": "Abrupt", "gradual": "Progressive", "valvula": "Sticking valve", "deriva_sensor": "Sensor drift"}


# ==============================================================================
# utilidades
# ==============================================================================
def logit(p):
    return np.log(p / (1 - p))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def tabla_tex(ruta: Path, cuerpo: str) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if ruta.stem in ANCHAS:  # tablas a dos columnas (table*)
        cuerpo = cuerpo.replace("\\begin{table}", "\\begin{table*}").replace("\\end{table}", "\\end{table*}")
    ruta.write_text(cuerpo.strip() + "\n", encoding="utf-8")


ANCHAS = {"tab_comun", "tab_dp", "tab_cstr", "tab_kpca"}


def lbf_condicional(ctx: rc.Contexto, previas: brp.Previas, filas: np.ndarray | None = None) -> np.ndarray:
    """log BF_n condicional en z_1 (V4) con unas previas alternativas, para las filas base de E."""
    E = ctx.E.iloc[:ctx.n_base]
    n_max = ctx.lbf.shape[1]
    out = np.full((ctx.n_base, n_max), np.nan)
    for k, (i, fuente) in enumerate(zip(E.id, E.fuente)):
        if filas is not None and not filas[k]:
            continue
        z = np.asarray(ctx.tray[i]["z"], float)
        if len(z) == 0:
            continue
        pr = brp.replace(previas, rho=ctx.rho.get(fuente, 0.0))
        l, _ = brp_v2.trayectoria_log_bf_condicional(z, pr)
        out[k, :len(l)] = l
    return out


# ==============================================================================
# 1. AUC de la evidencia (V4) y bootstrap por pozos
# ==============================================================================
def auc_evidencia(ctx: rc.Contexto) -> pd.DataFrame:
    E = ctx.E.iloc[:ctx.n_base]
    LB = ctx.lbf[:ctx.n_base]
    LBh = lbf_condicional(ctx, ctx.previas.escalar(homocedastica=True))
    lS = ctx.lS[:ctx.n_base]
    filas = []
    for cj in ("TEP-test", "3W"):
        en = (E.conjunto == cj).to_numpy() & (E.tau0 >= 0).to_numpy()
        dm = en & (E.clase == "deriva").to_numpy()
        for st in ("abrupta", "gradual", "valvula"):
            fm = en & (E.clase == "falla").to_numpy() & (E.subtipo == st).to_numpy()
            if not fm.any():
                continue
            f = dict(conjunto=cj, falla=st, n_falla=int(fm.sum()), n_deriva=int(dm.sum()))
            for n in (5, 10, 20):
                f[f"auc_n{n}"] = rc.auc(LB[fm, n - 1], LB[dm, n - 1])
            f["auc_comun_n10"] = rc.auc(LBh[fm, 9], LBh[dm, 9])
            f["auc_S"] = rc.auc(lS[fm], lS[dm])
            filas.append(f)
    return pd.DataFrame(filas)


def bootstrap_pozos(ctx: rc.Contexto) -> pd.DataFrame:
    """AUC del log BF en el 3W con remuestreo de POZOS (estratificado: pozos con fallas y pozos con
    cambios legítimos se remuestrean por separado, para que cada réplica tenga ambas clases)."""
    E = ctx.E.iloc[:ctx.n_base]
    LB = ctx.lbf[:ctx.n_base]
    w = (E.conjunto == "3W").to_numpy() & (E.tau0 >= 0).to_numpy()
    d = E[w].assign(k=np.where(w)[0])
    rng = np.random.default_rng(SEMILLA)
    pF = d[d.clase == "falla"].pozo.unique()
    pD = d[d.clase == "deriva"].pozo.unique()
    gF = {p: d.k[(d.clase == "falla") & (d.pozo == p)].to_numpy() for p in pF}
    gD = {p: d.k[(d.clase == "deriva") & (d.pozo == p)].to_numpy() for p in pD}
    filas = []
    for n in (5, 10, 20):
        base = rc.auc(LB[np.concatenate(list(gF.values())), n - 1], LB[np.concatenate(list(gD.values())), n - 1])
        bs = []
        for _ in range(B_BOOT):
            kF = np.concatenate([gF[p] for p in rng.choice(pF, len(pF))])
            kD = np.concatenate([gD[p] for p in rng.choice(pD, len(pD))])
            bs.append(rc.auc(LB[kF, n - 1], LB[kD, n - 1]))
        bs = np.array(bs)
        filas.append(dict(n=n, auc=base, ic95_inf=np.nanpercentile(bs, 2.5), ic95_sup=np.nanpercentile(bs, 97.5),
                          pozos_falla=len(pF), pozos_deriva=len(pD),
                          episodios_falla=int(sum(np.isfinite(LB[np.concatenate(list(gF.values())), n - 1]))),
                          episodios_deriva=int(sum(np.isfinite(LB[np.concatenate(list(gD.values())), n - 1])))))
    return pd.DataFrame(filas)


# ==============================================================================
# 2. Sensibilidad del BRP-TS (celda ambigua, umbrales fijos)
# ==============================================================================
def sensibilidad(ctx: rc.Contexto) -> pd.DataFrame:
    k, p0 = rc.KAPPA_SENS, rc.PI0_SENS
    d0, (dL, dU) = ctx.ajustar_brp("P7", k, p0)
    prior = ctx.previa(p0)
    prueba = (ctx.E.conjunto == "TEP-test").to_numpy()
    variantes = [("calibrated", {}, 1.0), ("prior means $\\times$0.5", dict(f_media=0.5), 1.0),
                 ("prior means $\\times$2", dict(f_media=2.0), 1.0),
                 ("prior variances $\\times$0.25", dict(f_var=0.25), 1.0),
                 ("prior variances $\\times$4", dict(f_var=4.0), 1.0),
                 ("$T_b$ grid $-$50\\%", dict(f_tb=0.5), 1.0), ("$T_b$ grid +50\\%", dict(f_tb=1.5), 1.0),
                 ("common residual variance", dict(homocedastica=True), 1.0),
                 ("$\\omega=0.5$", {}, 0.5), ("$\\omega=0$ (no spatial evidence)", {}, 0.0)]
    filas = []
    for nombre, kw, om in variantes:
        if kw:
            lb = lbf_condicional(ctx, ctx.previas.escalar(**kw))
            lb = np.vstack([lb, ctx.lbf[ctx.n_base:]])      # filas 3W-recal sin cambio (no se usan aquí)
        else:
            lb = ctx.lbf
        dv = ctx.decisiones_brp(k, prior, om, dL, dU, LBF=lb)
        c = rc.costos(dv, k)
        J = rc.costo_medio(dv[prueba], c[prueba], p0)
        cambio = float(np.mean(dv.accion.to_numpy()[prueba] != d0.accion.to_numpy()[prueba]))
        filas.append(dict(variante=nombre, J=J, cambio_decisiones=cambio))
    t = pd.DataFrame(filas)
    t["dJ_pct"] = (t.J / t.J.iloc[0] - 1) * 100
    t.attrs["umbrales"] = (dL, dU)
    return t


# ==============================================================================
# 3. Robustez con eta = 0.5 y 0.25 (todas las políticas re-ajustadas con cada eta)
# ==============================================================================
def _fija_eta(ctx, q, kappa, pi0, eta):
    dp = ctx.dec_fijas[ctx.dec_fijas.politica == q].copy()
    dp["costo"] = rc.costos(dp, kappa, eta)
    cal = dp[dp.conjunto == "TEP-train"]
    J = {cf: rc.costo_medio(g, g.costo.to_numpy(), pi0) for cf, g in cal.groupby("config")}
    return dp[dp.config == min(J, key=J.get)]


def _brp_eta(ctx, q, kappa, pi0, eta):
    prior = ctx.previa(pi0)
    ent = ctx.ent
    best, Jb = None, np.inf
    for dL in rc.GRILLA_D:
        for dU in rc.GRILLA_D:
            dd = ctx.decisiones_brp(kappa, prior, rc.OMEGA[q], dL, dU)
            c = rc.costos(dd, kappa, eta)
            J = rc.costo_medio(dd[ent], c[ent], pi0)
            if J < Jb:
                best, Jb = dd.assign(costo=c), J
    return best


def robustez_eta(ctx: rc.Contexto, etas=(0.5, 0.25)) -> pd.DataFrame:
    filas = []
    for eta in etas:
        t0 = time.time()
        J = []
        for kappa in rc.KAPPAS:
            for pi0 in rc.PI0S:
                for q in rc.POLITICAS:
                    d = _brp_eta(ctx, q, kappa, pi0, eta) if q in rc.OMEGA else _fija_eta(ctx, q, kappa, pi0, eta)
                    g = d[d.conjunto == "TEP-test"]
                    J.append(dict(kappa=kappa, pi0=pi0, politica=q, J=rc.costo_medio(g, g.costo.to_numpy(), pi0)))
        t = pd.DataFrame(J).pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
        a = t.div(t.min(axis=1), axis=0) - 1
        gan = t.idxmin(axis=1).value_counts()
        for q in rc.POLITICAS:
            filas.append(dict(eta=eta, politica=q, arrep_max=a[q].max(), arrep_medio=a[q].mean(),
                              celdas_ganadas=int(gan.get(q, 0))))
        print(f"    eta = {eta} listo ({time.time() - t0:.0f} s)")
    return pd.DataFrame(filas)


# ==============================================================================
# 4. Figuras
# ==============================================================================
def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})
    return plt


def fig_trayectorias(ctx: rc.Contexto) -> None:
    plt = _estilo()
    E = ctx.E.iloc[:ctx.n_base]
    LB = ctx.lbf[:ctx.n_base]
    prior = ctx.previa(0.2)
    pstar = 1 / (1 + 10)
    rng = np.random.default_rng(SEMILLA)
    prueba = (E.conjunto == "TEP-test").to_numpy() & (E.tau0 >= 0).to_numpy()
    fF = np.where(prueba & (E.subtipo == "gradual").to_numpy() & (E.clase == "falla").to_numpy())[0]
    fD = np.where(prueba & (E.clase == "deriva").to_numpy() & E.get("t_rampa", pd.Series(0, index=E.index)).fillna(0).gt(0).to_numpy()
                  & E.get("setpoint", pd.Series(np.nan, index=E.index)).notna().to_numpy())[0]
    selF = rng.choice(fF, min(25, len(fF)), replace=False)
    selD = rng.choice(fD, min(25, len(fD)), replace=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, sel, tit, col in ((axs[0], selF, "Progressive fault (IDV13)", "#b2182b"),
                              (axs[1], selD, "Ramped set-point change", "#2166ac")):
        for k in sel:
            l = LB[k]
            n = np.arange(0, np.sum(np.isfinite(l)) + 1)
            p = 1 / (1 + np.exp(-(logit(prior) + np.concatenate([[0.0], l[np.isfinite(l)]]))))
            ax.plot(n, p, color=col, linewidth=0.7, alpha=0.6)
        ax.axhline(pstar, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_title(tit)
        ax.set_xticks(range(0, 21, 4))
        ax.set_xlabel("Blocks after the alarm, $n$")
        ax.set_ylim(-0.02, 1.02)
    axs[0].set_ylabel("Posterior probability of a fault, $p_n$")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_trayectorias.{ext}")
    plt.close(fig)


def fig_mapa_y_ambiguedad(ctx: rc.Contexto, res: pd.DataFrame) -> pd.DataFrame:
    plt = _estilo()
    t = res[res.conjunto == "TEP-test"].pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
    a7 = t["P7"] / t.min(axis=1) - 1
    best = t.idxmin(axis=1)
    # mapa
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    K, P = list(rc.KAPPAS), list(rc.PI0S)
    M = np.array([[a7.loc[(k, p)] * 100 for k in K] for p in P])
    im = ax.imshow(M, cmap="Greys", vmin=0, vmax=max(15, M.max()), origin="lower", aspect="auto")
    for i, p in enumerate(P):
        for j, k in enumerate(K):
            ax.text(j, i, best.loc[(k, p)], ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.6 * max(15, M.max()) else "black")
    ax.set_xticks(range(len(K)), [str(k) for k in K])
    ax.set_yticks(range(len(P)), [str(p) for p in P])
    ax.set_xlabel("Cost ratio $\\kappa$")
    ax.set_ylabel("Fault base rate $\\pi_0$")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Regret of BRP-TS (%)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_mapa.{ext}")
    plt.close(fig)
    # ganancia frente a la ambigüedad (con la previa EN LA ALARMA, V4)
    filas = []
    for (k, p), r in t.iterrows():
        mb = r[rc.SIMPLES].min()
        filas.append(dict(kappa=k, pi0=p, ambiguedad=logit(ctx.previa(p)) - logit(1 / (1 + k)),
                          ganancia_P6=1 - r["P6"] / mb, ganancia_P7=1 - r["P7"] / mb,
                          mejor_base=r[rc.SIMPLES].idxmin()))
    amb = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.axhline(0, color="#999999", linewidth=0.6)
    ax.axvline(0, color="#999999", linewidth=0.6, linestyle=":")
    ax.scatter(amb.ambiguedad, 100 * amb.ganancia_P6, s=14, marker="o", facecolors="none",
               edgecolors="#2166ac", label="BRP-T")
    ax.scatter(amb.ambiguedad, 100 * amb.ganancia_P7, s=12, marker="s", color="#b2182b", label="BRP-TS")
    ax.set_xlabel("Prior ambiguity, $\\mathrm{logit}\\,\\pi_0^{A}-\\mathrm{logit}\\,p^\\ast$")
    ax.set_ylabel("Cost reduction vs best benchmark (%)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_ambiguedad.{ext}")
    plt.close(fig)
    return amb


def fig_calibracion() -> None:
    """Diagrama de confiabilidad del BRP-TS (V4) antes y después de recalibrar el factor de Bayes."""
    plt = _estilo()
    fuentes = [(REV / "calibracion_bf" / "sin_recalibrar" / "calibracion_curvas.csv", "(a) Raw Bayes factor"),
               (REV / "calibracion_bf" / "recal_BRP_TS" / "calibracion_curvas.csv", "(b) Recalibrated, $a\\log\\mathrm{BF}_n+c\\,\\ell_S$")]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    colores = {5: "#92c5de", 10: "#4393c3", 20: "#053061"}
    for ax, (ruta, tit) in zip(axs, fuentes):
        c = pd.read_csv(ruta)
        c = c[(c.version == "V4_corregida") & (c.politica == "P7") & (c.pi0 == 0.2)]
        for n in (5, 10, 20):
            g = c[c.n == n].sort_values("p_predicha")
            ax.plot(g.p_predicha, g.frecuencia_observada, "-o", color=colores[n], markersize=3, linewidth=1,
                    label=f"$n={n}$")
        ax.plot([0, 1], [0, 1], ":", color="#777777", linewidth=0.8)
        ax.axvline(1 / 11, color="#333333", linestyle="--", linewidth=0.7)
        ax.set_title(tit)
        ax.set_xlabel("Predicted probability of a fault, $p_n$")
    axs[0].set_ylabel("Observed fault frequency (weighted)")
    axs[0].legend(loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_calibracion.{ext}")
    plt.close(fig)


def fig_umbrales() -> None:
    plt = _estilo()
    u = pd.read_csv(REV / "c2_umbrales" / "c2_umbrales_derivados.csv")
    u = u[(u.kappa == 10) & (u.eta == 1.0)]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, (q, tit) in zip(axs, [("P6-PD", "BRP-T, derived thresholds"), ("P7-PD", "BRP-TS, derived thresholds")]):
        g = u[u.politica == q].sort_values("n")
        ax.step(g.n, g.d_U, where="mid", color="#b2182b", label="$d_U(n)$: intervene above")
        ax.step(g.n, -g.d_L, where="mid", color="#2166ac", label="$-d_L(n)$: retrain below")
        ax.axhline(0, color="#777777", linewidth=0.6)
        ax.set_title(f"{tit}, $\\kappa=10$")
        ax.set_xlabel("Blocks after the alarm, $n$")
        ax.set_xticks(range(0, 21, 4))
    axs[0].set_ylabel("Threshold relative to $\\mathrm{logit}\\,p^\\ast$")
    axs[0].legend(loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_umbrales_derivados.{ext}")
    plt.close(fig)


def fig_cstr() -> None:
    """Ejemplos del CSTR (re-simulados con las mismas semillas de 15_b1_cstr_simular.py)."""
    import importlib
    plt = _estilo()
    sim = importlib.import_module("15_b1_cstr_simular")
    esc = sim.escenarios()
    elegir = [("normal", 0.0, 0, "Normal", "#555555"), ("catalizador", 0.999, 0, "Catalyst decay", "#b2182b"),
              ("sesgo_T", 1.5, 0, "Bias, $T$ sensor", "#ef8a62"), ("sp_T", 1.0, 0, "Set-point +1 K", "#2166ac"),
              ("grado_CAA", 1.05, 0, "Feed grade +5%", "#67a9cf")]
    fig, axs = plt.subplots(3, 1, figsize=(6.6, 4.6), sharex=True)
    for tipo, val, rp, et, col in elegir:
        j = next(i for i, e in enumerate(esc) if e["tipo"] == tipo and abs(e["valor"] - val) < 1e-12 and e.get("rampa", 0) == rp)
        X = sim.simular(esc[j], [21], j)[0]
        t = np.arange(len(X))
        for ax, var in zip(axs, ("T", "CA", "FC")):
            ax.plot(t, X[:, sim.COLUMNAS.index(var)], linewidth=0.6, color=col, label=et)
    for ax, lab in zip(axs, ("$T$ (K)", "$C_A$ (kmol/m$^3$)", "$F_C$ (m$^3$/min)")):
        ax.axvline(sim.FIN_ENTRENO, color="#999999", linestyle=":", linewidth=0.8)
        ax.axvline(sim.INICIO, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_ylabel(lab)
    axs[0].legend(ncol=5, loc="upper left", fontsize=6.5, frameon=False)
    axs[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_cstr_ejemplos.{ext}")
    plt.close(fig)


# ==============================================================================
# 5. Tablas LaTeX
# ==============================================================================
def t_auc(auc: pd.DataFrame, boot: pd.DataFrame) -> None:
    fil = []
    for _, r in auc.iterrows():
        dat = "TEP" if r.conjunto == "TEP-test" else "3W"
        fil.append(f"{dat} & {SUBT[r.falla]} & {r.auc_n5:.2f} & {r.auc_n10:.2f} & {r.auc_n20:.2f} & "
                   f"{r.auc_comun_n10:.2f} & {r.auc_S:.2f} \\\\")
    b = boot.set_index("n")
    cuerpo = r"""
\begin{table}[t]
\caption{Discrimination between faults and legitimate changes (AUC). Temporal evidence $\log\mathrm{BF}_n$ after $n$ blocks, the same evidence with a common residual variance after 10 blocks (ablation), and spatial evidence $S$. Out-of-sample; 3W without re-tuning (well-level bootstrap 95\%% intervals: %s).}\label{tab:auc}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}llrrrrr@{}}
\toprule
 & & \multicolumn{3}{c}{Temporal, $n=$} & Common & \\
\cmidrule(lr){3-5}
Data & Fault type & 5 & 10 & 20 & $n{=}10$ & $S$ \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % (", ".join(f"$n={n}$: [{b.loc[n, 'ic95_inf']:.2f}, {b.loc[n, 'ic95_sup']:.2f}]" for n in (5, 10, 20)),
                  "\n".join(fil))
    tabla_tex(TAB / "tab_auc.tex", cuerpo)


def t_base(res: pd.DataFrame, ctx: rc.Contexto) -> None:
    b = res[(res.kappa == rc.KAPPA_BASE) & (res.pi0 == rc.PI0_BASE)].set_index(["conjunto", "politica"])
    fil = []
    for q in rc.POLITICAS:
        x, y = b.loc[("TEP-test", q)], b.loc[("3W", q)]
        fil.append(f"{NOMBRE[q]} & {pct(x.enmascaramiento)} & {pct(x.no_detectada)} & {pct(x.interv_falsa)} & "
                   f"{x.J:.2f} & {pct(y.enmascaramiento)} & {pct(y.no_detectada)} & {pct(y.interv_falsa)} & {y.J:.2f} \\\\")
    amb = logit(ctx.previa(rc.PI0_BASE)) - logit(1 / (1 + rc.KAPPA_BASE))
    cuerpo = r"""
\begin{table*}[t]
\caption{Behaviour of each policy at $\kappa=10$, $\pi_0=0.2$ (\%%). Masking: faults retrained on; undetected: faults never signalled; false interventions: legitimate changes intervened on. In this cell the prior at the alarm lies well above $p^\ast$ ($\logit\pi_0^{A}-\logit p^\ast=%.2f$), so both BRP variants act at the alarm.}\label{tab:base}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{Tennessee Eastman, test} & \multicolumn{4}{c}{3W wells (transfer)} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Policy & Masked & Undetected & False interv. & $J$ & Masked & Undetected & False interv. & $J$ \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table*}""" % (amb, "\n".join(fil))
    tabla_tex(TAB / "tab_base.tex", cuerpo)


def t_robustez(rob1: pd.DataFrame, rob_eta: pd.DataFrame) -> None:
    r = rob1[rob1.version == "V4_corregida"].set_index(["conjunto", "politica"])
    e = rob_eta.set_index(["eta", "politica"])
    fil = []
    for q in rc.POLITICAS:
        x = r.loc[("TEP-test", q)]
        y = r.loc[("3W", q)]
        z = r.loc[("3W-recal", q)]
        fil.append(f"{NOMBRE[q]} & {pct(x.arrep_max)} & {pct(x.arrep_medio)} & {int(x.celdas_ganadas)} & "
                   f"{pct(e.loc[(0.5, q)].arrep_max)} & {pct(e.loc[(0.25, q)].arrep_max)} & "
                   f"{pct(y.arrep_max)} & {pct(y.arrep_medio)} & {pct(z.arrep_max)} \\\\")
    cuerpo = r"""
\begin{table*}[t]
\caption{Robustness over the 35 cells of the map $\kappa\times\pi_0$: maximum and mean regret relative to the best policy of each cell (\%%), and cells in which each policy is best. $\eta$: cost of waiting for a signalled fault relative to an undetected one (all policies re-calibrated for each $\eta$). 3W: transfer without re-tuning; recal.: label-free rescaling of the residual variances only (\cref{sec:portability}). Each policy uses its own monitor; \cref{tab:common} isolates the decision layer.}\label{tab:robustness}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Tennessee Eastman, test} & \multicolumn{3}{c}{3W wells} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}
 & \multicolumn{3}{c}{$\eta=1$ (base)} & $\eta=0.5$ & $\eta=0.25$ & & & recal. \\
\cmidrule(lr){2-4}
Policy & Max & Mean & Won & Max & Max & Max & Mean & Max \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table*}""" % "\n".join(fil)
    tabla_tex(TAB / "tab_robustez.tex", cuerpo)


def t_sensibilidad(sens: pd.DataFrame) -> None:
    fil = [f"{r.variante} & {r.J:.3f} & {r.dJ_pct:+.1f} & {pct(r.cambio_decisiones)} \\\\" for _, r in sens.iterrows()]
    dL, dU = sens.attrs["umbrales"]
    cuerpo = r"""
\begin{table}[t]
\caption{Sensitivity of BRP-TS to its hyperparameters and ablations (TEP test, $\kappa=10$, $\pi_0=0.1$, thresholds fixed at the calibrated $(d_L,d_U)=(%s,%s)$).}\label{tab:sensitivity}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
Variant & $J$ & $\Delta J$ (\%%) & Changed (\%%) \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % ((lambda v: r"\infty" if v == float("inf") else f"{v:g}")(dL), (lambda v: r"\infty" if v == float("inf") else f"{v:g}")(dU), "\n".join(fil))
    tabla_tex(TAB / "tab_sensibilidad.tex", cuerpo)


def t_comun() -> None:
    """Monitor común: TEP (P0, PR, P4, P5, P6, P7) y 3W con recalibración conjunta (PT4b)."""
    mc = pd.read_csv(REV / "pt2" / "V4_corregida" / "monitor_comun_robustez.csv").set_index(["conjunto", "politica"])
    r4 = pd.read_csv(REV / "pt4" / "V4_corregida" / "recal3w_robustez.csv")
    fil = []
    for q in ["P0", "PR", "P4", "P5", "P6", "P7"]:
        x = mc.loc[("TEP-test", q)]
        y = mc.loc[("3W", q)]
        fil.append(f"{NOMBRE[q]} & {pct(x.arrep_max)} & {pct(x.arrep_medio)} & {int(x.celdas_ganadas)} & "
                   f"{pct(y.arrep_max)} & {pct(y.arrep_medio)} & {int(y.celdas_ganadas)} \\\\")
    cuerpo = r"""
\begin{table}[t]
\caption{Decision layer on a common monitor: all policies use the same static PCA monitor and differ only in the action after the alarm (regret over the 35 cells, \%%). PR retrains on every alarm. 3W: transfer without re-tuning.}\label{tab:common}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{TEP test} & \multicolumn{3}{c}{3W wells} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & Max & Mean & Won & Max & Mean & Won \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % "\n".join(fil)
    tabla_tex(TAB / "tab_comun.tex", cuerpo)
    r4.to_csv(SAL_CSV / "pt4_recal3w_robustez_copia.csv", index=False)


def t_cstr() -> None:
    det = pd.read_csv(REV / "b1_cstr" / "evaluacion" / "b1_deteccion_auc.csv")
    rob = pd.read_csv(REV / "b1_cstr" / "evaluacion" / "b1_robustez.csv")
    nom = {"sesgo_T0": "Bias, $T_0$ sensor", "sesgo_T": "Bias, $T$ sensor (in loop)", "catalizador": "Catalyst decay",
           "ensuciamiento": "Jacket fouling", "deriva_T": "Drift, $T$ sensor", "sp_T": "Set-point of $T$",
           "prod_FA": "Production rate $F_A$", "grado_CAA": "Feed grade $C_{AA}$"}
    orden = ["sesgo_T0", "sesgo_T", "catalizador", "ensuciamiento", "deriva_T", "sp_T", "prod_FA", "grado_CAA"]
    fil = []
    pca = det[det.monitor == "PCA"].set_index("tipo")
    kp = det[det.monitor != "PCA"].set_index("tipo")
    for t in orden:
        a, b = pca.loc[t], kp.loc[t]
        cl = "F" if a.clase == "falla" else "D"
        if cl == "F":
            fil.append(f"{nom[t]} & {cl} & {pct(a.deteccion, 0)} & {a.auc_n10:.2f} & {a.auc_n20:.2f} & {a.auc_S:.2f} & "
                       f"{pct(b.deteccion, 0)} & {b.auc_n20:.2f} \\\\")
        else:
            fil.append(f"{nom[t]} & {cl} & {pct(a.deteccion, 0)} & -- & -- & -- & {pct(b.deteccion, 0)} & -- \\\\")
    r = rob.set_index(["calibracion", "grupo", "politica"])
    def g(c, gr, q):
        try:
            x = r.loc[(c, gr, q)]
            return f"{pct(x.arrep_max)} / {pct(x.arrep_medio)}"
        except KeyError:
            return "--"
    filas_r = []
    for q in ["P0", "PR", "P4", "P5", "P6", "P7", "P7-PD"]:
        filas_r.append(f"{NOMBRE[q]} & \\multicolumn{{3}}{{l}}{{{g('nativa', 'monitor_comun', q)}}} & "
                       f"\\multicolumn{{4}}{{l}}{{{g('transferida_TEP', 'monitor_comun', q)}}} \\\\")
    arl = pca.loc["ARL0_min"].deteccion / 60
    arlk = kp.loc["ARL0_min"].deteccion / 60
    cuerpo = r"""
\begin{table}[t]
\caption{Continuous stirred-tank reactor (test runs 21--30). Top: detection by the static monitor and discrimination of each fault from the legitimate changes (AUC of $\log\mathrm{BF}_n$ and of $S$); F: fault, D: legitimate change. Mean time between false alarms: %.1f\,h (PCA), %.1f\,h (KPCA). Bottom: worst-case / mean regret (\%%) on a common PCA monitor, with the layer calibrated on the reactor's training runs (native) or on the Tennessee Eastman process (transferred).}\label{tab:cstr}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}
\toprule
 & & \multicolumn{4}{c}{PCA} & \multicolumn{2}{c}{KPCA} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}
Event & & Det.\,\%% & $n{=}10$ & $n{=}20$ & $S$ & Det.\,\%% & $n{=}20$ \\
\midrule
%s
\midrule
Policy & \multicolumn{3}{l}{Native} & \multicolumn{4}{l}{Transferred from TEP} \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % (arl, arlk, "\n".join(fil), "\n".join(filas_r))
    tabla_tex(TAB / "tab_cstr.tex", cuerpo)


def t_kpca() -> None:
    det = pd.read_csv(REV / "a3_kpca" / "a3_deteccion_auc.csv")
    rob = pd.read_csv(REV / "a3_kpca" / "a3_robustez.csv")
    mon = {"PCA": "PCA", "kpca_lee": "KPCA, SPE of Lee et al.", "kpca_exacta": "KPCA, exact SPE"}
    fil = []
    for m in ["PCA", "kpca_lee", "kpca_exacta"]:
        d = det[(det.monitor == m) & (det.fuente == "TEP")].set_index("falla")
        arl = d.loc["ARL0_h"].deteccion_fallas
        fil.append(f"{mon[m]} & {pct(d.loc['abrupta'].deteccion_fallas, 0)} & {pct(d.loc['abrupta'].deteccion_cambios, 0)} & "
                   f"{arl:.0f} & {d.loc['abrupta'].auc_n20:.2f} & {d.loc['gradual'].auc_n20:.2f} & {d.loc['valvula'].auc_n20:.2f} \\\\")
    r = rob[(rob.conjunto == "TEP-test") & (rob.alcance == "por_monitor")].set_index(["monitor", "politica"])
    fr = []
    for m in ["PCA", "kpca_lee", "kpca_exacta"]:
        cel = []
        for q in ["P0", "PR", "P4", "P6"]:
            x = r.loc[(m, q)]
            cel.append(f"{pct(x.arrep_max)}")
        fr.append(f"{mon[m]} & " + " & ".join(cel) + " & & \\\\")
    cuerpo = r"""
\begin{table}[t]
\caption{Kernel PCA monitor (Tennessee Eastman, test). Top: detection of abrupt faults and of legitimate changes, mean time between false alarms (ARL$_0$, h), and AUC of $\log\mathrm{BF}_{20}$ per fault type. Bottom: worst-case regret (\%%) within each monitor; $S$ is not defined for KPCA, so only BRP-T is evaluated.}\label{tab:kpca}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Monitor & Det. F & Det. D & ARL$_0$ & Abrupt & Progr. & Valve \\
\midrule
%s
\midrule
 & P0 & PR & P4 & P6 & & \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % ("\n".join(fil), "\n".join(fr))
    tabla_tex(TAB / "tab_kpca.tex", cuerpo)


def t_dp() -> None:
    c2 = pd.read_csv(REV / "c2_umbrales" / "c2_robustez.csv")
    c = c2[(c2.eta == 1.0)].set_index(["grupo", "conjunto", "politica"])
    fil = []
    for q, n in [("P6", "P6 BRP-T, grid"), ("P6-PD", "P6 BRP-T, derived"), ("P6-PD-nc", "P6, derived, uncalibrated BF"),
                 ("P7", "P7 BRP-TS, grid"), ("P7-PD", "P7 BRP-TS, derived"), ("P7-PD-nc", "P7, derived, uncalibrated BF")]:
        x = c.loc[("todas", "TEP-test", q)]
        y = c.loc[("monitor_comun", "3W", q)]
        fil.append(f"{n} & {pct(x.arrep_max)} & {pct(x.arrep_medio)} & {pct(y.arrep_max)} & {pct(y.arrep_medio)} \\\\")
    cuerpo = r"""
\begin{table}[t]
\caption{Thresholds selected by grid search on the training cost (one pair per cell) versus thresholds derived by backward induction (one problem per $\kappa$, no search), $\eta=1$. Worst-case / mean regret (\%%). Uncalibrated: the raw Bayes factor ($a=c=1$) is used in the dynamic programme.}\label{tab:dp}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{TEP test} & \multicolumn{2}{c}{3W, common monitor} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Thresholds & Max & Mean & Max & Mean \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % "\n".join(fil)
    tabla_tex(TAB / "tab_dp.tex", cuerpo)


def t_post() -> None:
    p = pd.read_csv(REV / "pt2_monitor" / "V4_corregida" / "post_reentreno_resumen.csv")
    nom = {"fault abrupta": "Fault, abrupt", "fault gradual": "Fault, progressive (IDV13)", "fault valvula": "Fault, sticking valve",
           "set-point step": "Set-point step", "set-point ramp 10 h": "Set-point ramp, 10\\,h",
           "set-point ramp 20 h": "Set-point ramp, 20\\,h", "set-point ramp 30 h": "Set-point ramp, 30\\,h",
           "set-point ramp 40 h": "Set-point ramp, 40\\,h", "mode transition": "Mode transition"}
    orden = ["fault abrupta", "fault gradual", "fault valvula", "set-point step", "set-point ramp 10 h",
             "set-point ramp 20 h", "set-point ramp 30 h", "set-point ramp 40 h", "mode transition"]
    p = p.set_index("tipo")
    fil = []
    for t in orden:
        if t not in p.index:
            continue
        x = p.loc[t]
        med = "--" if pd.isna(x.mediana_horas_realarma) else f"{x.mediana_horas_realarma:.1f}"
        fil.append(f"{nom.get(t, t)} & {int(x.episodios)} & {pct(x.frac_excede_congelado, 0)} & "
                   f"{pct(x.frac_excede_reajustado, 1)} & {pct(x.frac_realarma_reajustado, 0)} & {med} \\\\")
    cuerpo = r"""
\begin{table}[t]
\caption{Monitoring after the decision (Tennessee Eastman, test). Fraction of post-decision samples above the limit with the frozen model and with the model refitted on the 20\,h after the estimated end of the transition, fraction of episodes that alarm again after the refit, and median time to the new alarm.}\label{tab:post}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Samples above limit (\%%)} & Re-alarm & Median \\
\cmidrule(lr){3-4}
Episode type & $N$ & Frozen & Refitted & (\%%) & (h) \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % "\n".join(fil)
    tabla_tex(TAB / "tab_post.tex", cuerpo)


def t_estres() -> None:
    r = pd.read_csv(REV / "pt3" / "V4_corregida" / "estres_resumen.csv")
    det = pd.read_csv(REV / "pt3" / "V4_corregida" / "estres_deteccion.csv")
    nom = {"deriva_sensor": "Smooth sensor drift", "ruido_sensor": "Sensor noise increase",
           "cambio_mas_deriva": "Legit. change + sensor drift", "control_sin_falla": "Legit. change alone (control)"}
    fil = []
    for (e, k), g in r.groupby(["escenario", "k"], sort=False):
        g = g.set_index("politica")
        d = det[(det.escenario == e) & (det.k == k)].alarma.iloc[0]
        cel = [pct(g.loc[q].reentrenar_medio, 0) if q in g.index else "--" for q in ["P4", "P5", "P6", "P7"]]
        fil.append(f"{nom.get(e, e)} & {k:g} & {pct(d, 0)} & " + " & ".join(cel) + " \\\\")
    cuerpo = r"""
\begin{table}[t]
\caption{Stress tests outside the hypotheses (Tennessee Eastman test runs). Faults injected on three sensors with magnitude $k$ (reference standard deviations at the end of the episode): fraction detected and fraction retrained on (masked), averaged over the 35 cells (\%%). In the last two rows the event is a legitimate change, and retraining is the correct action.}\label{tab:stress}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Scenario & $k$ & Detected & P4 & P5 & P6 & P7 \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % "\n".join(fil)
    tabla_tex(TAB / "tab_stress.tex", cuerpo)


def t_misspec() -> None:
    r = pd.read_csv(REV / "pt2" / "V4_corregida" / "error_especificacion_peor_caso.csv").set_index(["conjunto", "politica"])
    fil = []
    for q in ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"]:
        if ("TEP-test", q) not in r.index:
            continue
        x, y = r.loc[("TEP-test", q)], r.loc[("3W", q)]
        fil.append(f"{NOMBRE[q]} & {pct(x.arrep_max_cualquier_error)} & {pct(x.arrep_medio_cualquier_error)} & "
                   f"{pct(y.arrep_max_cualquier_error)} & {pct(y.arrep_medio_cualquier_error)} \\\\")
    cuerpo = r"""
\begin{table}[t]
\caption{Regret when the plant mis-estimates the cost ratio and the base rate: policies are calibrated for $(\hat\kappa,\hat\pi_0)$ with $\hat\kappa\in\{\kappa/2,\kappa,2\kappa\}$ and the odds of $\hat\pi_0$ scaled by $\{1/2,1,2\}$, and evaluated at the true $(\kappa,\pi_0)$; worst case and mean over the 35 cells and the nine error combinations (\%%).}\label{tab:misspec}
\footnotesize
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{TEP test} & \multicolumn{2}{c}{3W wells} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Policy & Max & Mean & Max & Mean \\
\midrule
%s
\bottomrule
\end{tabular*}
\end{table}""" % "\n".join(fil)
    tabla_tex(TAB / "tab_misspec.tex", cuerpo)


def copiar_figuras() -> None:
    import shutil
    pares = [(REV / "pt2_monitor" / "V4_corregida" / "fig_post_reentreno.pdf", "fig_post_reentreno.pdf"),
             (REV / "pt2" / "V4_corregida" / "fig_qq_residuos.pdf", "fig_qq_residuos.pdf")]
    for a, b in pares:
        if a.exists():
            shutil.copy(a, FIG / b)


def main() -> None:
    t0 = time.time()
    for d in (SAL_CSV, TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    print("Manuscrito revisado (V4): cargando...")
    ctx = rc.cargar("V4_corregida", verbose=False)
    print(f"  previa en la alarma: d_F = {ctx.d_F:.4f}, d_D = {ctx.d_D:.4f}")
    res = pd.read_csv(REV / "pt1" / "resultados_por_celda_V4_corregida.csv")
    rob1 = pd.read_csv(REV / "pt1" / "robustez_por_version.csv")

    print("  AUC de la evidencia y bootstrap por pozos...")
    auc = auc_evidencia(ctx)
    boot = bootstrap_pozos(ctx)
    auc.to_csv(SAL_CSV / "auc_evidencia_V4.csv", index=False)
    boot.to_csv(SAL_CSV / "auc_3w_bootstrap_pozos_V4.csv", index=False)
    print("  sensibilidad del BRP-TS...")
    sens = sensibilidad(ctx)
    sens.to_csv(SAL_CSV / "sensibilidad_P7_V4.csv", index=False)
    print("  robustez con eta = 0.5 y 0.25 (todas las políticas)...")
    rob_eta = robustez_eta(ctx)
    rob_eta.to_csv(SAL_CSV / "robustez_eta_V4.csv", index=False)
    print("  figuras...")
    fig_trayectorias(ctx)
    amb = fig_mapa_y_ambiguedad(ctx, res)
    amb.to_csv(SAL_CSV / "ganancia_vs_ambiguedad_V4.csv", index=False)
    print("  tablas...")
    t_auc(auc, boot)
    t_base(res, ctx)
    t_robustez(rob1, rob_eta)
    t_sensibilidad(sens)
    t_comun()
    t_cstr()
    t_kpca()
    t_dp()
    t_post()
    t_estres()
    t_misspec()
    copiar_figuras()
    fig_calibracion()
    fig_umbrales()
    fig_cstr()

    pd.set_option("display.width", 200)
    print("\nAUC (V4):")
    print(auc.round(3).to_string(index=False))
    print("\nBootstrap por pozos (3W):")
    print(boot.round(3).to_string(index=False))
    print(f"\nSensibilidad del BRP-TS (umbrales {sens.attrs['umbrales']}):")
    print(sens.round(4).to_string(index=False))
    print("\nRobustez con eta:")
    print(rob_eta.round(4).to_string(index=False))
    print("\nGanancia frente a la ambigüedad (con previa en la alarma):")
    print(amb.round(4).to_string(index=False))
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Tablas en {TAB}; figuras en {FIG}")


if __name__ == "__main__":
    main()
