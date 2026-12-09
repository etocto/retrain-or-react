"""Revisión JPC — B1, paso 2: evaluación completa en el reactor continuo (CSTR) con verdad conocida.

Usa los episodios de 15_b1_cstr_simular.py y repite, sin cambiar nada del método, la cadena del
manuscrito (04_politicas.procesar -> versión V4_corregida de revision_comun):

  1. Simulación de las políticas P0-P4 y entradas de P5-P7 con el monitor PCA (mismo código que el TEP).
     Horizonte de diagnóstico del CSTR: 200 min (decisión de planta, fijada antes de evaluar), así
     L = 10 muestras y n_max = 20 bloques, como en el TEP.
  2. Dos calibraciones de la capa de decisión:
       nativa        todo (previas, d_F/d_D, KDE de S, umbrales y configuraciones de P1-P5) se calibra en
                     CSTR-entrenamiento (corridas 1-15) y se evalúa en CSTR-prueba (corridas 21-30)
       transferida   todo se calibra en TEP-entrenamiento y se aplica al CSTR sin reajuste
                     (prueba de transferencia, como el 3W en el manuscrito)
  3. Umbrales derivados por programación dinámica (13_c2_umbrales_dp.py) con la calibración nativa:
     P6-PD y P7-PD (escalas a, c estimadas en CSTR-entrenamiento).
  4. Monitor no lineal (14_a3_kpca.py, Lee et al. 2004) con calibración nativa: P0, PR, P4, P6.
  5. Mapa de 35 celdas (kappa x pi0) con eta = 1; robustez frente a todas las referencias y frente al
     monitor común; detección, ARL0 y AUC del log BF por subtipo; desglose por tipo de evento en la
     celda base y en la ambigua.

Uso:
    python 02_scripts/16_b1_cstr_evaluar.py
    python 02_scripts/16_b1_cstr_evaluar.py --prueba 4 --sin-kpca      # con episodios_cstr_prueba4
Salidas en 03_resultados/05_revision/b1_cstr/.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brp  # noqa: E402
import config as cfg  # noqa: E402
import revision_comun as rc  # noqa: E402

pol = importlib.import_module("04_politicas")
cal = importlib.import_module("12_calibracion_bf")
c2 = importlib.import_module("13_c2_umbrales_dp")
a3 = importlib.import_module("14_a3_kpca")

DIR_SAL = rc.DIR_REVISION / "b1_cstr"
DIR_EPISODIOS = cfg.DIR_PROCESADOS / "episodios"
# El horizonte del CSTR (200 min; L = 10, n_max = 20) se fija en 14_a3_kpca.py a nivel de módulo
assert abs(pol.HORIZONTE_H["CSTR"] - 200 / 60) < 1e-12
CONJ = "CSTR-test"
CELDAS_DESGLOSE = ((rc.KAPPA_BASE, rc.PI0_BASE), (rc.KAPPA_SENS, rc.PI0_SENS))


# ==============================================================================
def simular_politicas(eps: list[dict], nucleos: int):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=nucleos, verbose=0, batch_size=4)(delayed(a3.procesar_04)(e) for e in eps)
    meta = pd.DataFrame([m for m, _, _ in res])
    reg = pd.DataFrame([f for _, fs, _ in res for f in fs])
    tray = {t["id"]: t for _, _, t in res}
    extra = pd.DataFrame([dict(id=e["id"], tipo_cstr=e["tipo_cstr"], valor_cstr=e["valor_cstr"]) for e in eps])
    return meta.merge(extra, on="id"), reg, tray


def decisiones_pd(ctx: rc.Contexto, esc: dict, inc: dict, kappa: float, pi0: float, eta: float = 1.0) -> dict:
    n_max = ctx.lbf.shape[1]
    E = ctx.E
    tau, L = E.tau0.to_numpy(), E.L.to_numpy()
    prior = ctx.previa(pi0)
    out = {}
    for nombre, (q, a, c) in {"P6-PD": ("P6", esc["a_P6"], 0.0), "P7-PD": ("P7", esc["a_P7"], esc["c_P7"])}.items():
        acc_pd = c2.resolver(kappa, eta, a, inc, n_max)
        l0 = brp.logit(prior) + c * rc.OMEGA[q] * ctx.lS
        accion, n = c2.decidir_pd(l0, ctx.lbf, a, acc_pd)
        d = E[rc.COLUMNAS_E].copy()
        d["accion"] = np.where(tau < 0, "ninguna", np.where(accion == 1, "I", "R"))
        d["t_dec"] = np.where(tau < 0, -1, tau + n * L)
        d["costo"] = rc.costos(d, kappa, eta)
        out[nombre] = d
    return out


def mapa(contextos: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """contextos: {etiqueta: (ctx, politicas, usar_pd, esc, inc)}. Devuelve métricas por celda y las
    decisiones de las celdas de desglose."""
    filas, guardar = [], []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            for etq, (ctx, pols, usar_pd, esc, inc) in contextos.items():
                d = {}
                for q in pols:
                    d[q] = ctx.ajustar_brp(q, kappa, pi0)[0] if q in rc.OMEGA else ctx.ajustar_fija(q, kappa, pi0)[0]
                if usar_pd:
                    d.update(decisiones_pd(ctx, esc, inc, kappa, pi0))
                for q, g in d.items():
                    g = g[g.conjunto == CONJ]
                    filas.append(dict(kappa=kappa, pi0=pi0, calibracion=etq, politica=q,
                                      **rc.metricas(g, g.costo.to_numpy(), pi0)))
                    if (kappa, pi0) in CELDAS_DESGLOSE:
                        guardar.append(g.assign(kappa=kappa, pi0=pi0, calibracion=etq, politica=q))
        print(f"    kappa = {kappa} listo")
    return pd.DataFrame(filas), pd.concat(guardar, ignore_index=True)


def robustez(res: pd.DataFrame) -> pd.DataFrame:
    capa = {"P6", "P7", "P6-PD", "P7-PD"}
    grupos = {"todas": rc.SIMPLES + ["PR"], "monitor_comun": ["P0", "PR", "P4", "P5"]}
    filas = []
    for etq, g in res.groupby("calibracion"):
        t = g.pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
        for grupo, refs in grupos.items():
            if "KPCA" in etq and grupo == "todas":   # con KPCA solo hay monitor común (P0, PR, P4)
                continue
            refs_ok = [c for c in refs if c in t.columns]
            for q in [c for c in t.columns if c in capa] + refs_ok:
                cols = refs_ok + ([q] if q not in refs_ok else [])
                tt = t[cols]
                aa = tt.div(tt.min(axis=1), axis=0) - 1
                filas.append(dict(calibracion=etq, grupo=grupo, politica=q, arrep_max=float(aa[q].max()),
                                  arrep_medio=float(aa[q].mean()),
                                  celdas_ganadas=int((tt.idxmin(axis=1) == q).sum())))
    return pd.DataFrame(filas)


def desglose(dec: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    d = dec.merge(meta[["id", "tipo_cstr", "valor_cstr"]], on="id")
    d["enmascarada"] = (d.clase == "falla") & (d.accion == "R")
    d["interv_falsa"] = (d.clase == "deriva") & (d.accion == "I")
    d["no_detectada"] = d.accion == "ninguna"
    return (d.groupby(["kappa", "pi0", "calibracion", "politica", "clase", "subtipo", "tipo_cstr"])
            [["enmascarada", "interv_falsa", "no_detectada"]].mean().reset_index())


def deteccion_auc(ctx: rc.Contexto, monitor: str) -> pd.DataFrame:
    E = ctx.E.iloc[:ctx.n_base]
    LB = ctx.lbf[:ctx.n_base]
    meta = ctx.meta.set_index("id")
    pr = (E.conjunto == CONJ).to_numpy()
    tipo = meta.loc[E.id, "tipo_cstr"].to_numpy()
    dm = pr & (E.clase == "deriva").to_numpy() & (E.tau0 >= 0).to_numpy()
    filas = []
    for t in sorted(set(tipo[pr])):
        sel = pr & (tipo == t)
        cl = E.clase[sel].iloc[0]
        fila = dict(monitor=monitor, clase=cl, tipo=t, n=int(sel.sum()), deteccion=float((E.tau0[sel] >= 0).mean()),
                    retardo_min_mediana=float(np.median((E.tau0[sel] - E.inicio[sel])[E.tau0[sel] >= 0]))
                    if (E.tau0[sel] >= 0).any() else np.nan)
        if cl == "falla":
            fm = sel & (E.tau0 >= 0).to_numpy()
            for n in (5, 10, 20):
                fila[f"auc_n{n}"] = rc.auc(LB[fm, n - 1], LB[dm, n - 1])
            if np.isfinite(ctx.lS[:ctx.n_base][fm]).any() and np.any(ctx.lS[:ctx.n_base] != 0):
                fila["auc_S"] = rc.auc(ctx.lS[:ctx.n_base][fm], ctx.lS[:ctx.n_base][dm])
        filas.append(fila)
    m = ctx.meta[ctx.meta.n_monitoreo_pre > 0]
    filas.append(dict(monitor=monitor, clase="normal", tipo="ARL0_min", n=int(m.falsas_pre_P0.sum()),
                      deteccion=float(m.n_monitoreo_pre.sum() / max(m.falsas_pre_P0.sum(), 1))))
    filas.append(dict(monitor=monitor, clase="-", tipo="componentes_mediana", n=len(ctx.meta),
                      deteccion=float(ctx.meta.a.median())))
    return pd.DataFrame(filas)


def main() -> None:
    import joblib
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prueba", type=int, default=0, help="usa episodios_cstr_pruebaN.joblib")
    p.add_argument("--sin-kpca", action="store_true")
    p.add_argument("--nucleos", type=int, default=-1)
    args = p.parse_args()
    t0 = time.time()
    pd.set_option("display.width", 220)
    sufijo = f"_prueba{args.prueba}" if args.prueba else ""
    sal = DIR_SAL / ("evaluacion" + sufijo)
    sal.mkdir(parents=True, exist_ok=True)

    eps = joblib.load(DIR_EPISODIOS / f"episodios_cstr{sufijo}.joblib")
    print(f"B1: {len(eps)} episodios del CSTR. Simulando políticas con el monitor PCA (04_politicas)...")
    meta, reg, tray = simular_politicas(eps, args.nucleos)
    meta.to_csv(sal / "episodios_meta_cstr.csv", index=False)
    reg.to_csv(sal / "registros_politicas_cstr.csv", index=False)
    joblib.dump(tray, sal / "trayectorias_cstr.joblib", compress=3)
    print(f"  listo ({time.time() - t0:.0f} s); L = {int(meta.L.median())}, componentes (mediana) = "
          f"{int(meta.a.median())}")

    # --- calibración nativa ---------------------------------------------------------------
    ctx_n = rc.cargar("V4_corregida", meta=meta, reg=reg, tray=tray, verbose=False, fuente_cal="CSTR")
    esc = cal.ajustar_escalas(ctx_n)
    inc = c2.incrementos(ctx_n, ctx_n.lbf.shape[1])
    print(f"  calibración nativa: d_F = {ctx_n.d_F:.3f}, d_D = {ctx_n.d_D:.3f}; escalas a(BRP-T) = "
          f"{esc['a_P6']:.3f}, a(BRP-TS) = {esc['a_P7']:.3f}, c = {esc['c_P7']:.3f}")

    # --- calibración transferida desde el TEP ------------------------------------------------
    ctx0 = rc.cargar("V4_corregida", verbose=False)
    mt = ctx0.meta[ctx0.meta.fuente == "TEP"]
    ctx_t = rc.cargar("V4_corregida", meta=pd.concat([mt, meta], ignore_index=True),
                      reg=pd.concat([ctx0.reg[ctx0.reg.id.isin(mt.id)], reg], ignore_index=True),
                      tray={**ctx0.tray, **tray}, verbose=False, fuente_cal="TEP")
    print(f"  calibración transferida (TEP): d_F = {ctx_t.d_F:.3f}, d_D = {ctx_t.d_D:.3f}")

    contextos = {"nativa": (ctx_n, rc.SIMPLES + ["PR", "P6", "P7"], True, esc, inc),
                 "transferida_TEP": (ctx_t, rc.SIMPLES + ["PR", "P6", "P7"], False, None, None)}
    dets = [deteccion_auc(ctx_n, "PCA")]

    # --- monitor KPCA (calibración nativa) ----------------------------------------------------
    if not args.sin_kpca:
        t1 = time.time()
        mk, rk, tk = a3.simular(eps, meta.drop(columns=["S"]), "kpca_lee", True, args.nucleos)
        ctx_k = rc.cargar("V4_corregida", meta=mk, reg=rk, tray=tk, verbose=False, fuente_cal="CSTR")
        contextos["nativa_KPCA"] = (ctx_k, ["P0", "PR", "P4", "P6"], False, None, None)
        dets.append(deteccion_auc(ctx_k, "KPCA (Lee et al., 2004)"))
        print(f"  monitor KPCA listo ({time.time() - t1:.0f} s)")

    det = pd.concat(dets, ignore_index=True)
    det.to_csv(sal / "b1_deteccion_auc.csv", index=False)
    print("  mapa de 35 celdas...")
    res, dec = mapa(contextos)
    res.to_csv(sal / "b1_resultados_por_celda.csv", index=False)
    rob = robustez(res)
    rob.to_csv(sal / "b1_robustez.csv", index=False)
    des = desglose(dec, meta)
    des.to_csv(sal / "b1_desglose_por_tipo.csv", index=False)
    pd.DataFrame([dict(**esc, d_F_nativa=ctx_n.d_F, d_D_nativa=ctx_n.d_D, d_F_TEP=ctx_t.d_F, d_D_TEP=ctx_t.d_D,
                       rho_CSTR=ctx_n.rho.get("CSTR"), sigma2_F=ctx_n.previas.sigma2_F,
                       sigma2_D=ctx_n.previas.sigma2_D)]).to_csv(sal / "b1_calibracion.csv", index=False)

    print("\nDetección (monitor estático), retardo de la alarma y AUC del log BF en CSTR-prueba:")
    print(det.round(3).to_string(index=False))
    print("\nRobustez en CSTR-prueba (peor caso / media del arrepentimiento, celdas ganadas):")
    print(rob.pivot_table(index=["calibracion", "grupo", "politica"],
                          values=["arrep_max", "arrep_medio", "celdas_ganadas"]).round(4).to_string())
    for k, p0 in CELDAS_DESGLOSE:
        b = res[(res.kappa == k) & (res.pi0 == p0)]
        print(f"\nCelda kappa = {k}, pi0 = {p0}:")
        print(b[["calibracion", "politica", "J", "enmascaramiento", "interv_falsa", "no_detectada", "retardo_h"]]
              .round(4).to_string(index=False))
    print("\nDesglose por tipo de evento (celda ambigua, calibración nativa; fracciones):")
    q = des[(des.kappa == rc.KAPPA_SENS) & (des.pi0 == rc.PI0_SENS) & (des.calibracion == "nativa")
            & des.politica.isin(["P4", "P5", "P6", "P7", "P7-PD"])]
    print(q.pivot_table(index=["clase", "tipo_cstr"], columns="politica",
                        values=["enmascarada", "interv_falsa"]).round(2).to_string())
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
