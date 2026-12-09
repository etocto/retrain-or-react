"""Revisión JPC — PT4: recalibración CONJUNTA de la escala del ruido y los umbrales en el 3W (R1.6).

El artículo concluía que, para transferir la política a un proceso nuevo, hay que recalibrar
juntas la escala del ruido y los umbrales, pero eso no se probó. Aquí se prueba con validación
cruzada por pozos (los 5 pliegues de 03_preparar_episodios.py): cada pliegue se evalúa con lo
aprendido en los OTROS pliegues, y las decisiones fuera de muestra se juntan para calcular el costo.

Variantes de la capa de decisión (BRP-T = P6, BRP-TS = P7):
  transferida      escala y umbrales del TEP (lo enviado)
  solo_escala      escala del ruido reescalada sin etiquetas con los otros pozos; umbrales del TEP
  solo_umbrales    umbrales reajustados con los episodios ETIQUETADOS de los otros pozos; escala del TEP
  conjunta         escala reescalada sin etiquetas + umbrales reajustados en los otros pozos
Referencias P0-P5:
  transferidas     configuración elegida en TEP (lo enviado)
  reajustadas      configuración reajustada con los episodios etiquetados de los otros pozos (comparación justa
                   con la variante conjunta, que también usa etiquetas de otros pozos)

Advertencia que el script repite en su salida: el brazo de cambios legítimos del 3W tiene 8 episodios
en 3 pozos y solo 2 de los 5 pliegues los contienen; los umbrales reajustados se apoyan en muy pocos
cambios legítimos. Por eso se informa un intervalo bootstrap por pozos.

Lee 03_resultados/02_politicas/. Escribe en 03_resultados/05_revision/pt4/<versión>/.

Uso:
    python 02_scripts/11_pt4_recal3w.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brp  # noqa: E402
import brp_v2  # noqa: E402
import revision_comun as rc  # noqa: E402

B_BOOT = 1000
SEMILLA = 2026


def J_de(d: pd.DataFrame, c: np.ndarray, pi0: float) -> float:
    return rc.costo_medio(d, c, pi0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="V4_corregida", choices=list(rc.VERSIONES))
    args = p.parse_args()
    t0 = time.time()
    sal = rc.DIR_REVISION / "pt4" / args.version
    sal.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    print(f"PT4, versión {args.version}. Cargando...")
    ctx = rc.cargar(args.version, verbose=False)
    cond, _, estricta = ctx.ajustes
    Eb = ctx.E.iloc[:ctx.n_base]
    w3 = (Eb.conjunto == "3W").to_numpy()
    E3 = Eb[w3].reset_index(drop=True)
    lS3 = ctx.lS[:ctx.n_base][w3]
    LBF_tep = ctx.lbf[:ctx.n_base][w3]              # escala del TEP (transferida)
    pliegues = sorted(E3.pliegue.dropna().unique())
    print(f"  3W: {len(E3)} episodios, {E3.pozo.nunique()} pozos, pliegues {[f"{k:g}" for k in pliegues]}")
    print("  " + E3.groupby(["pliegue", "clase"]).size().unstack(fill_value=0).to_string().replace("\n", "\n  "))

    # --- evidencia con la escala estimada SIN etiquetas en los otros pliegues --------------
    ent = (Eb.conjunto == "TEP-train").to_numpy()
    s2_tep = brp.escala_residual([np.asarray(ctx.tray[i]["z"], float) for i in Eb.id[ent]])
    fun = brp_v2.trayectoria_log_bf_condicional if cond else brp.trayectoria_log_bf
    n_max = LBF_tep.shape[1]
    LBF_esc = {}       # por pliegue k: evidencia de TODOS los episodios del 3W con la escala estimada sin k
    for k in pliegues:
        otros = E3.id[E3.pliegue != k]
        f = brp.escala_residual([np.asarray(ctx.tray[i]["z"], float) for i in otros]) / s2_tep
        pr = brp.replace(ctx.previas, rho=ctx.rho.get("3W", 0.0), sigma2_F=ctx.previas.sigma2_F * f,
                         sigma2_D=ctx.previas.sigma2_D * f)
        M = np.full((len(E3), n_max), np.nan)
        for r, i in enumerate(E3.id):
            z = np.asarray(ctx.tray[i]["z"], float)
            if len(z):
                l, _ = fun(z, pr)
                M[r, :len(l)] = l
        LBF_esc[k] = M
        print(f"  pliegue {k:g}: factor de escala (sin etiquetas, otros pozos) = {f:.4f}")

    tau = E3.tau0.to_numpy()
    L = E3.L.to_numpy()

    def decidir(LBF, prior, kappa, omega, dL, dU, filas):
        a, n = brp_v2.decidir(LBF[filas], np.ones_like(LBF[filas], dtype=bool), lS3[filas], prior, omega,
                              1 / (1 + kappa), dL, dU, estricta)
        d = E3.loc[filas, rc.COLUMNAS_E].copy()
        tt = tau[filas]
        d["accion"] = np.where(tt < 0, "ninguna", np.where(a == 1, "I", "R"))
        d["t_dec"] = np.where(tt < 0, -1, tt + n * L[filas])
        return d

    def ajustar_umbrales(LBF, prior, kappa, pi0, omega, filas):
        mejor, Jm = None, np.inf
        for dL in rc.GRILLA_D:
            for dU in rc.GRILLA_D:
                d = decidir(LBF, prior, kappa, omega, dL, dU, filas)
                J = J_de(d, rc.costos(d, kappa), pi0)
                if np.isfinite(J) and J < Jm:
                    mejor, Jm = (dL, dU), J
        return mejor

    dec3 = ctx.dec_fijas[ctx.dec_fijas.conjunto == "3W"]
    filas_res, por_episodio = [], []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            prior = ctx.previa(pi0)
            acciones = {}
            # --- capa de decisión ---
            for q, omega in rc.OMEGA.items():
                _, u_tep = ctx.ajustar_brp(q, kappa, pi0)
                for var in ("transferida", "solo_escala", "solo_umbrales", "conjunta"):
                    partes = []
                    for k in pliegues:
                        test = np.flatnonzero((E3.pliegue == k).to_numpy())
                        trn = np.flatnonzero((E3.pliegue != k).to_numpy())
                        LB = LBF_esc[k] if var in ("solo_escala", "conjunta") else LBF_tep
                        u = u_tep
                        if var in ("solo_umbrales", "conjunta"):
                            u = ajustar_umbrales(LB, prior, kappa, pi0, omega, trn) or u_tep
                        partes.append(decidir(LB, prior, kappa, omega, *u, test))
                    acciones[f"{q}_{var}"] = pd.concat(partes)
            # --- referencias ---
            for q in rc.SIMPLES + ["PR"]:
                dq = dec3[dec3.politica == q]
                _, cfg_tep = ctx.ajustar_fija(q, kappa, pi0)
                acciones[f"{q}_transferida"] = dq[dq.config == cfg_tep].copy()
                partes = []
                for k in pliegues:
                    pozos_k = set(E3.id[E3.pliegue == k])
                    trn = dq[~dq.id.isin(pozos_k)].copy()
                    trn["costo"] = rc.costos(trn, kappa)
                    Jc = {cf: J_de(g, g.costo.to_numpy(), pi0) for cf, g in trn.groupby("config")}
                    Jc = {c_: v for c_, v in Jc.items() if np.isfinite(v)}
                    cf = min(Jc, key=Jc.get) if Jc else cfg_tep
                    partes.append(dq[(dq.config == cf) & dq.id.isin(pozos_k)])
                acciones[f"{q}_reajustada"] = pd.concat(partes)
            for nombre, d in acciones.items():
                d = d.copy()
                d["costo"] = rc.costos(d, kappa)
                m = rc.metricas(d, d.costo.to_numpy(), pi0)
                filas_res.append(dict(kappa=kappa, pi0=pi0, politica=nombre, **m))
                por_episodio.append(d.assign(kappa=kappa, pi0=pi0, politica=nombre)[
                    ["kappa", "pi0", "politica", "id", "clase", "subtipo", "accion", "costo"]])
        print(f"    kappa = {kappa} listo ({time.time() - t0:.0f} s)")

    res = pd.DataFrame(filas_res)
    res.to_csv(sal / "recal3w_resultados_por_celda.csv", index=False)
    pe = pd.concat(por_episodio, ignore_index=True).merge(E3[["id", "pozo"]], on="id")
    pe.to_csv(sal / "recal3w_decisiones_por_episodio.csv", index=False)

    # --- robustez sobre las 35 celdas en dos comparaciones ----------------------------------
    t = res.pivot_table(index=["kappa", "pi0"], columns="politica", values="J")
    comparaciones = {
        "como_enviado (referencias transferidas)": [f"{q}_transferida" for q in rc.SIMPLES],
        "justa (referencias reajustadas en otros pozos)": [f"{q}_reajustada" for q in rc.SIMPLES],
        "monitor_comun (P0, P4, P5, PR reajustadas; mismo monitor estático)":
            [f"{q}_reajustada" for q in ("P0", "P4", "P5", "PR")],
    }
    capa = [c for c in t.columns if c.startswith(("P6_", "P7_"))]
    filas_rob = []
    for nombre, refs in comparaciones.items():
        for c in capa:
            cols = refs + [c]
            tt = t[cols]
            aa = tt.div(tt.min(axis=1), axis=0) - 1
            gan = tt.idxmin(axis=1).value_counts()
            for q in cols:
                filas_rob.append(dict(comparacion=nombre, capa_evaluada=c, politica=q, arrep_max=aa[q].max(),
                                      arrep_medio=aa[q].mean(), celdas_ganadas=int(gan.get(q, 0))))
    rob = pd.DataFrame(filas_rob)
    rob.to_csv(sal / "recal3w_robustez.csv", index=False)

    # --- bootstrap por pozos: J de cada variante de P7 relativo a la mejor referencia reajustada ---
    # Bootstrap estratificado: se remuestrean por separado los pozos con cambios legítimos y los
    # pozos solo con fallas, para que cada réplica tenga ambas clases (sin eso, J no está definido).
    rng = np.random.default_rng(SEMILLA)
    pozos_D = E3.pozo[E3.clase == "deriva"].unique()
    pozos_F = np.setdiff1d(E3.pozo.unique(), pozos_D)
    filas_b = []
    grupos_ref = {"todas_reajustadas": [f"{q}_reajustada" for q in rc.SIMPLES],
                  "monitor_comun_reajustadas": [f"{q}_reajustada" for q in ("P0", "P4", "P5", "PR")]}
    for (kappa, pi0), (nombre_ref, refs) in [(c, r) for c in ((rc.KAPPA_BASE, rc.PI0_BASE), (rc.KAPPA_SENS, rc.PI0_SENS))
                                              for r in grupos_ref.items()]:
        g = pe[(pe.kappa == kappa) & (pe.pi0 == pi0)]
        variantes = [f"{q}_{v}" for q in ("P6", "P7") for v in ("transferida", "solo_escala", "solo_umbrales", "conjunta")]
        tabla = {nm: g[g.politica == nm].set_index("id") for nm in refs + variantes}
        rel = {v: [] for v in variantes}
        for _ in range(B_BOOT):
            mues = np.r_[rng.choice(pozos_D, len(pozos_D), replace=True),
                         rng.choice(pozos_F, len(pozos_F), replace=True)]
            ids = np.concatenate([E3.id[E3.pozo == w].to_numpy() for w in mues])
            def J(nm):
                d = tabla[nm].loc[ids]
                return J_de(d, d.costo.to_numpy(), pi0)
            mejor_ref = np.nanmin([J(r) for r in refs])
            for v in variantes:
                rel[v].append(J(v) / mejor_ref - 1)
        for v, x in rel.items():
            x = np.asarray(x, float)
            filas_b.append(dict(kappa=kappa, pi0=pi0, referencias=nombre_ref, variante=v, mediana=float(np.nanmedian(x)),
                                ic95_inf=float(np.nanquantile(x, 0.025)), ic95_sup=float(np.nanquantile(x, 0.975)),
                                validas=int(np.isfinite(x).sum())))
    boot = pd.DataFrame(filas_b)
    boot.to_csv(sal / "recal3w_bootstrap_pozos.csv", index=False)

    print("\nADVERTENCIA: el 3W tiene 8 cambios legítimos en 3 pozos (2 de 5 pliegues); los umbrales "
          "reajustados se apoyan en muy pocos cambios.")
    print("\nRobustez sobre las 35 celdas (arrepentimiento máximo / medio / celdas ganadas):")
    for nombre in comparaciones:
        r = rob[(rob.comparacion == nombre) & rob.politica.str.startswith(("P6_", "P7_"))]
        print(f"--- {nombre}")
        print(r[["politica", "arrep_max", "arrep_medio", "celdas_ganadas"]].round(3).to_string(index=False))
        rr = rob[(rob.comparacion == nombre) & (rob.capa_evaluada == "P7_conjunta")
                 & ~rob.politica.str.startswith(("P6_", "P7_"))]
        print("  referencias (frente a P7_conjunta):")
        print(rr[["politica", "arrep_max", "arrep_medio", "celdas_ganadas"]].round(3).to_string(index=False))
    b = res[(res.kappa == rc.KAPPA_BASE) & (res.pi0 == rc.PI0_BASE)].set_index("politica")
    print(f"\nCaso base kappa={rc.KAPPA_BASE}, pi0={rc.PI0_BASE}:")
    print(b[["J", "enmascaramiento", "no_detectada", "interv_falsa"]].round(3).to_string())
    print("\nBootstrap por pozos: J de cada variante / J de la mejor referencia del grupo - 1:")
    print(boot.round(3).to_string(index=False))
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
