"""Revisión JPC — PT2 (parte que necesita los datos crudos de los episodios del TEP).

  reentreno     R4.4  Qué pasa DESPUÉS de reentrenar: con el modelo reajustado, ¿la falla queda
                      absorbida (no vuelve a alarmar) y el cambio legítimo queda acomodado (sin
                      alarmas persistentes)? Se compara con mantener el modelo congelado.
  componentes   R3.3  Sensibilidad al número de componentes del PCA (varianza acumulada 85 %,
                      90 % = caso enviado y 95 %), con todas las reglas sobre el mismo monitor
                      estático (P0, PR, P4, P5, P6, P7). Con 90 % se verifica que se reproducen las
                      alarmas y trayectorias de 04_politicas.py.

Lee 01_datos/processed/episodios/episodios_tep.joblib (o la carpeta de RRR_DATOS si la definiste)
y 03_resultados/02_politicas/. Escribe en 03_resultados/05_revision/pt2_monitor/.

Uso (desde la carpeta raíz del proyecto):
    python 02_scripts/09_pt2_monitor.py                         # las dos partes (unos minutos)
    python 02_scripts/09_pt2_monitor.py --partes reentreno
    python 02_scripts/09_pt2_monitor.py --partes componentes --sin_adwin   # más rápido, sin P4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import monitoreo as mo  # noqa: E402
import brp  # noqa: E402
import brp_v2  # noqa: E402
import revision_comun as rc  # noqa: E402

HORIZONTE_H = 10.0           # TEP, igual que 04_politicas.py
PERIODO_H = 0.05
N_BLOQUES = 20
GRILLA_DELTA = (0.002, 0.01, 0.05, 0.2)
MONITOREO_MIN_H = 10.0       # horas mínimas de monitoreo tras el reajuste para evaluar
CPVS = (0.85, 0.90, 0.95)


def cargar_episodios() -> list[dict]:
    import joblib
    ruta = cfg.DIR_PROCESADOS / "episodios" / "episodios_tep.joblib"
    if not ruta.exists():
        sys.exit(f"No encuentro {ruta}. Si los datos están fuera de Drive, define RRR_DATOS como en 03-05.")
    return joblib.load(ruta)


# ==============================================================================
# R4.4: después del reentrenamiento
# ==============================================================================
def parte_reentreno(ctx: rc.Contexto, eps: dict, sal: Path) -> pd.DataFrame:
    """Para cada episodio de TEP-prueba con alarma: el modelo se reajusta con W muestras (la misma
    longitud que el entrenamiento original) a partir del fin estimado de la transición
    t_r = tau + 1 + j_s * L, y se monitorea el resto del registro con el modelo reajustado y con el
    modelo congelado. Para una falla, volver a alarmar significa que no quedó absorbida; para un
    cambio legítimo, las alarmas tras el reajuste son falsas alarmas."""
    E = ctx.E.iloc[:ctx.n_base]
    sel = E[(E.conjunto == "TEP-test") & (E.tau0 >= 0)]
    tipos = rc_tipo(E)
    cond = ctx.ajustes[0]
    fun = brp_v2.trayectoria_log_bf_condicional if cond else brp.trayectoria_log_bf
    pr = brp.replace(ctx.previas, rho=ctx.rho.get("TEP", 0.0))
    filas, series = [], {}
    r = mo.PERSISTENCIA
    for _, e in sel.iterrows():
        ep = eps[e.id]
        X = np.asarray(ep["X"], float)
        T, fin, tau, L = len(X), int(ep["fin_entreno"]), int(e.tau0), int(e.L)
        z = np.asarray(ctx.tray[e.id]["z"], float)
        _, js = fun(z, pr)
        j_s = int(js[-1]) if len(js) else 0
        W = fin
        t_r = tau + 1 + j_s * L
        t_mon = t_r + W
        fila = dict(id=e.id, clase=e.clase, subtipo=e.subtipo, tipo=tipos[e.name], tau0=tau, j_s_bloques=j_s,
                    t_reajuste=t_r)
        if t_mon + int(MONITOREO_MIN_H / PERIODO_H) > T:
            fila["evaluable"] = False
            filas.append(fila)
            continue
        mod0, _ = mo.ajustar_calibrado(X[:fin])
        mod1, _ = mo.ajustar_calibrado(X[t_r:t_mon])
        seg = X[t_mon:]
        ex0 = mod0.spe(seg) > mod0.limite
        ex1 = mod1.spe(seg) > mod1.limite
        horas = len(seg) * PERIODO_H
        a1 = mo.primera_alarma(ex1, 0, r)
        fila.update(evaluable=True, horas_monitoreo=horas,
                    frac_excede_congelado=float(ex0.mean()), frac_excede_reajustado=float(ex1.mean()),
                    alarmas_por_10h_congelado=mo.contar_alarmas(ex0, 0, len(seg), r) / horas * 10,
                    alarmas_por_10h_reajustado=mo.contar_alarmas(ex1, 0, len(seg), r) / horas * 10,
                    realarma_reajustado=bool(a1 >= 0), horas_hasta_realarma=a1 * PERIODO_H if a1 >= 0 else np.nan)
        filas.append(fila)
        series[e.id] = dict(X=X, fin=fin, tau=tau, t_r=t_r, t_mon=t_mon, mod0=mod0, mod1=mod1)
    t = pd.DataFrame(filas)
    t.to_csv(sal / "post_reentreno_episodios.csv", index=False)
    ev = t[t.evaluable == True]  # noqa: E712
    res = (ev.groupby(["clase", "tipo"]).agg(
        episodios=("id", "size"), frac_excede_congelado=("frac_excede_congelado", "median"),
        frac_excede_reajustado=("frac_excede_reajustado", "median"),
        alarmas_10h_congelado=("alarmas_por_10h_congelado", "mean"),
        alarmas_10h_reajustado=("alarmas_por_10h_reajustado", "mean"),
        frac_realarma_reajustado=("realarma_reajustado", "mean"),
        mediana_horas_realarma=("horas_hasta_realarma", "median")).reset_index())
    res["no_evaluables"] = [int(((t.clase == c) & (t.tipo == tp) & (t.evaluable == False)).sum())  # noqa: E712
                            for c, tp in zip(res.clase, res.tipo)]
    res.to_csv(sal / "post_reentreno_resumen.csv", index=False)
    figura_reentreno(ev, series, sal)
    return res


def rc_tipo(E: pd.DataFrame) -> pd.Series:
    import importlib
    return importlib.import_module("08_pt2_analisis")._tipo_cambio(E)


def figura_reentreno(ev: pd.DataFrame, series: dict, sal: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "legend.frameon": False})
    casos = []
    for clase, tipo, titulo in (("falla", "fault gradual", "Progressive fault (IDV13): model refitted on faulty data"),
                                ("deriva", None, "Set-point ramp: model refitted after the change")):
        g = ev[(ev.clase == clase) & ((ev.tipo == tipo) if tipo else ev.tipo.str.startswith("set-point ramp"))]
        if len(g) == 0:
            continue
        g = g.sort_values("frac_excede_reajustado")
        casos.append((g.iloc[len(g) // 2].id, titulo))      # episodio mediano (determinista)
    if not casos:
        return
    fig, axs = plt.subplots(len(casos), 1, figsize=(6.6, 2.4 * len(casos)), sharex=False)
    axs = np.atleast_1d(axs)
    for ax, (i, titulo) in zip(axs, casos):
        s = series[i]
        X = s["X"]
        t = np.arange(len(X)) * PERIODO_H
        r0 = s["mod0"].spe(X) / s["mod0"].limite
        ax.plot(t, r0, color="#8a8984", linewidth=0.7, label="frozen model")
        r1 = s["mod1"].spe(X[s["t_mon"]:]) / s["mod1"].limite
        ax.plot(t[s["t_mon"]:], r1, color="#1c5cab", linewidth=0.8, label="refitted model")
        ax.axhline(1, color="#e34948", linestyle="--", linewidth=0.8)
        ax.axvline(s["tau"] * PERIODO_H, color="#5c5b56", linestyle=":", linewidth=0.8)
        ax.axvspan(s["t_r"] * PERIODO_H, s["t_mon"] * PERIODO_H, color="#cde2fb", alpha=0.6, label="refit window")
        ax.set_yscale("log")
        ax.set_ylabel("SPE / limit")
        ax.set_title(titulo, loc="left", fontsize=8.5)
    axs[-1].set_xlabel("Time (h)")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(sal / f"fig_post_reentreno.{ext}", dpi=300)
    plt.close(fig)


# ==============================================================================
# R3.3: número de componentes
# ==============================================================================
def _procesar_estatico(ep: dict, cpv: float, con_adwin: bool):
    """Parte estática de 04_politicas.procesar con otra varianza acumulada (P0, P4 y entradas de P5-P7)."""
    mo.ModeloPCA.__init__.__defaults__ = (cpv, mo.ALFA, 1.0)
    X = np.asarray(ep["X"], dtype=float)
    T, fin, ini = len(X), int(ep["fin_entreno"]), int(ep["inicio"])
    normal = ep["clase"] == "normal"
    desde = T if normal else ini
    r = mo.PERSISTENCIA
    mod, spe_cv = mo.ajustar_calibrado(X[:fin])
    spe = mod.spe(X)
    logspe = np.log(np.maximum(spe, mo.EPS))
    excede = spe > mod.limite
    H = int(round(HORIZONTE_H / PERIODO_H))
    L = int(np.ceil(H / N_BLOQUES))
    log_cv = np.log(np.maximum(spe_cv, mo.EPS))
    mu_ref, sd_ref = mo.referencia_bloques(log_cv, L)
    rho = mo.autocorrelacion_bloques(log_cv, L)
    tau = mo.primera_alarma(excede, desde, r)
    falsas0 = mo.contar_alarmas(excede, fin, desde, r)
    filas = [dict(id=ep["id"], politica="P0", param="-", valor=np.nan, accion="I" if tau >= 0 else "ninguna",
                  t_decision=int(tau), t_alarma=int(tau), act_post=0, falsas_pre=int(falsas0))]
    if con_adwin:
        t_corte = T if tau < 0 else tau + 1
        for d in GRILLA_DELTA:
            det = mo.detecciones_adwin(spe[:t_corte], fin, d)
            post = det[det >= desde]
            t_adw = int(post[0]) if post.size else -1
            if t_adw >= 0 and (tau < 0 or t_adw < tau):
                acc, t_dec = "R", t_adw
            elif tau >= 0:
                acc, t_dec = "I", tau
            else:
                acc, t_dec = "ninguna", -1
            filas.append(dict(id=ep["id"], politica="P4", param="delta", valor=d, accion=acc, t_decision=int(t_dec),
                              t_alarma=int(tau), act_post=0, falsas_pre=int(falsas0)))
    tray = dict(id=ep["id"], L=L, n_max=N_BLOQUES, rho=rho, tau=tau, z=np.empty(0, np.float32), S=np.nan)
    if tau >= 0:
        ref = mo.referencia_nnv(mod, X, spe, fin, tau - r + 1)
        c = mo.contribuciones_nnv(mod, X[tau - r + 1:tau + 1], ref)
        b = mo.medias_bloque(logspe[tau + 1:], L)[:N_BLOQUES]
        tray.update(z=((b - mu_ref) / sd_ref).astype(np.float32), S=mo.indice_dispersion(c))
    meta = dict(id=ep["id"], a=mod.a, L=L, n_max=N_BLOQUES, rho_bloques=rho, tau0=tau, S=tray["S"],
                n_monitoreo_pre=desde - fin, falsas_pre_P0=falsas0)
    return meta, filas, tray


def parte_componentes(ctx0: rc.Contexto, eps: dict, sal: Path, con_adwin: bool, nucleos: int) -> pd.DataFrame:
    from joblib import Parallel, delayed
    meta_orig = ctx0.meta[ctx0.meta.fuente == "TEP"].copy()
    lista = [eps[i] for i in meta_orig.id if i in eps]
    filas_rob, filas_auc, control = [], [], []
    for cpv in CPVS:
        t0 = time.time()
        res = Parallel(n_jobs=nucleos, batch_size=8)(delayed(_procesar_estatico)(e, cpv, con_adwin) for e in lista)
        m = pd.DataFrame([a for a, _, _ in res]).set_index("id")
        reg = pd.DataFrame([f for _, fs, _ in res for f in fs])
        tray = {t["id"]: t for _, _, t in res}
        meta = meta_orig.set_index("id").copy()
        for c in m.columns:
            meta[c] = m[c]
        meta = meta.reset_index()
        print(f"    CPV = {cpv:.2f}: simulación lista ({time.time() - t0:.0f} s); componentes (mediana) = "
              f"{int(m.a.median())}")
        if abs(cpv - 0.90) < 1e-9:   # control de reproducción
            o = ctx0.meta.set_index("id").loc[m.index]
            dz = max((np.max(np.abs(np.asarray(tray[i]["z"], float) - np.asarray(ctx0.tray[i]["z"], float)))
                      if len(tray[i]["z"]) and len(tray[i]["z"]) == len(ctx0.tray[i]["z"]) else 0.0) for i in m.index)
            control.append(dict(alarmas_iguales=bool((o.tau0.to_numpy() == m.tau0.to_numpy()).all()),
                                max_dif_z=float(dz)))
            print(f"    CONTROL (CPV 0,90): alarmas idénticas a 04 = {control[-1]['alarmas_iguales']}, "
                  f"diferencia máxima en z = {control[-1]['max_dif_z']:.2e}")
        ctx = rc.cargar(ctx0.version, meta=meta, reg=reg, tray=tray, verbose=False)
        comunes = ["P0", "PR", "P5", "P6", "P7"] + (["P4"] if con_adwin else [])
        for kappa in rc.KAPPAS:
            for pi0 in rc.PI0S:
                Js = {}
                for q in comunes:
                    d = ctx.ajustar_brp(q, kappa, pi0)[0] if q in rc.OMEGA else ctx.ajustar_fija(q, kappa, pi0)[0]
                    g = d[d.conjunto == "TEP-test"]
                    Js[q] = (rc.costo_medio(g, g.costo.to_numpy(), pi0), rc.metricas(g, g.costo.to_numpy(), pi0))
                Jm = min(v[0] for v in Js.values())
                for q, (J, mt) in Js.items():
                    filas_rob.append(dict(cpv=cpv, kappa=kappa, pi0=pi0, politica=q, J=J, arrepentimiento=J / Jm - 1,
                                          enmascaramiento=mt["enmascaramiento"], interv_falsa=mt["interv_falsa"]))
        E = ctx.E.iloc[:ctx.n_base]
        LB = ctx.lbf[:ctx.n_base]
        en = (E.conjunto == "TEP-test").to_numpy() & (E.tau0 >= 0).to_numpy()
        dm = en & (E.clase == "deriva").to_numpy()
        for st in ("abrupta", "gradual", "valvula"):
            fm = en & (E.clase == "falla").to_numpy() & (E.subtipo == st).to_numpy()
            fila = dict(cpv=cpv, falla=st, n_falla=int(fm.sum()), n_deriva=int(dm.sum()),
                        deteccion_fallas=float((E.tau0[(E.conjunto == "TEP-test") & (E.clase == "falla")
                                                       & (E.subtipo == st)] >= 0).mean()),
                        deteccion_cambios=float((E.tau0[(E.conjunto == "TEP-test") & (E.clase == "deriva")] >= 0).mean()))
            for n in (5, 10, 20):
                fila[f"auc_n{n}"] = rc.auc(LB[fm, n - 1], LB[dm, n - 1])
            fila["auc_S"] = rc.auc(ctx.lS[:ctx.n_base][fm], ctx.lS[:ctx.n_base][dm])
            filas_auc.append(fila)
        pre = meta[meta.n_monitoreo_pre > 0]
        filas_auc.append(dict(cpv=cpv, falla="ARL0_h", n_falla=int(pre.falsas_pre_P0.sum()),
                              n_deriva=int(pre.n_monitoreo_pre.sum()),
                              deteccion_fallas=float(pre.n_monitoreo_pre.sum() / max(pre.falsas_pre_P0.sum(), 1) * PERIODO_H)))
    det = pd.DataFrame(filas_rob)
    det.to_csv(sal / "componentes_detalle.csv", index=False)
    rob = det.groupby(["cpv", "politica"]).arrepentimiento.agg(arrep_max="max", arrep_medio="mean").reset_index()
    gan = det.loc[det.groupby(["cpv", "kappa", "pi0"]).J.idxmin()].groupby(["cpv", "politica"]).size()
    rob["celdas_ganadas"] = [int(gan.get((c, q), 0)) for c, q in zip(rob.cpv, rob.politica)]
    rob.to_csv(sal / "componentes_robustez.csv", index=False)
    pd.DataFrame(filas_auc).to_csv(sal / "componentes_auc_deteccion.csv", index=False)
    pd.DataFrame(control).to_csv(sal / "componentes_control.csv", index=False)
    return rob


# ==============================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="V4_corregida", choices=list(rc.VERSIONES))
    p.add_argument("--partes", nargs="+", default=["reentreno", "componentes"], choices=["reentreno", "componentes"])
    p.add_argument("--sin_adwin", action="store_true", help="omite P4 en 'componentes' (más rápido)")
    p.add_argument("--nucleos", type=int, default=-1)
    args = p.parse_args()
    t0 = time.time()
    sal = rc.DIR_REVISION / "pt2_monitor" / args.version
    sal.mkdir(parents=True, exist_ok=True)
    print(f"PT2 (datos crudos), versión {args.version}. Cargando...")
    ctx = rc.cargar(args.version, verbose=False)
    eps = {e["id"]: e for e in cargar_episodios()}
    print(f"  {len(eps)} episodios del TEP cargados ({time.time() - t0:.0f} s)")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    if "reentreno" in args.partes:
        print("\n=== reentreno ===")
        print(parte_reentreno(ctx, eps, sal).round(3).to_string(index=False))
        print(f"  ({time.time() - t0:.0f} s)")
    if "componentes" in args.partes:
        print("\n=== componentes ===")
        rob = parte_componentes(ctx, eps, sal, not args.sin_adwin, args.nucleos)
        print(rob.pivot(index="politica", columns="cpv", values=["arrep_max", "arrep_medio", "celdas_ganadas"])
              .round(3).to_string())
        print(pd.read_csv(sal / "componentes_auc_deteccion.csv").round(3).to_string(index=False))
        print(f"  ({time.time() - t0:.0f} s)")
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
