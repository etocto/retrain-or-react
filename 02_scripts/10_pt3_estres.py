"""Revisión JPC — PT3: pruebas de estrés y verificación de ajuste del modelo (Revisor 2).

El Revisor 2 pregunta qué pasa cuando los supuestos no se cumplen: fallas suaves, degradación de
sensores, fallas simultáneas a un cambio legítimo, y trayectorias que no corresponden a ninguna
hipótesis. Aquí se construyen esos escenarios inyectando perturbaciones en episodios REALES de la
partición de prueba del TEP (no se usan para calibrar nada) y se aplican las políticas tal como
quedaron calibradas en TEP-entrenamiento (versión del PT1, por defecto V4_corregida).

Escenarios (todos son fallas de sensor; la acción correcta es intervenir):
  deriva_sensor        corridas normales + deriva aditiva en una medición (falla SUAVE):
                       sesgo = k * desv_j * (t - t0) / 10 h, con k = 3 (moderada) y 6 (severa)
  ruido_sensor         corridas normales + ruido creciente en una medición (degradación de precisión):
                       desv. extra = k * desv_j * min(1, (t - t0) / 10 h)
  cambio_mas_deriva    cambios legítimos de prueba + deriva de sensor simultánea (falla y cambio a la vez)
  control_sin_falla    los mismos cambios legítimos sin inyección (control: debe reproducir 04)

Verificación de ajuste ("ninguna hipótesis explica la trayectoria"): A_n = max_H log p(z_2:n | z_1, H).
Si A_n cae por debajo del percentil 1 de los episodios de ENTRENAMIENTO (mismo n), la capa no decide
y escala la alarma al ingeniero. Se reporta con qué frecuencia ocurre en entrenamiento (~1 % por
construcción), en la prueba original y en cada escenario.

Lee 01_datos/processed/episodios/episodios_tep.joblib y 03_resultados/02_politicas/.
Escribe en 03_resultados/05_revision/pt3/<versión>/.

Uso:
    python 02_scripts/10_pt3_estres.py
    python 02_scripts/10_pt3_estres.py --nucleos 4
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
import brp  # noqa: E402
import brp_v2  # noqa: E402
import revision_comun as rc  # noqa: E402

pm = importlib.import_module("09_pt2_monitor")

SEMILLA = 2026
T0 = 600                      # muestra del cambio en el TEP (30 h)
RAMPA = 200                   # 10 h en muestras de 3 min
MAGNITUDES = (3.0, 6.0)
VARIABLES_POR_CORRIDA = 3
N_MEDICIONES = 22             # XMEAS 1-22 son las primeras 22 columnas
CUANTIL_AJUSTE = 0.01
N_AJUSTE = (10, 20)


# ==============================================================================
# Escenarios
# ==============================================================================
def construir(eps: dict, E: pd.DataFrame) -> list[dict]:
    rng = np.random.default_rng(SEMILLA)
    nuevos = []
    normales = [e for e in eps.values() if e["clase"] == "normal" and e.get("particion") == "test"]
    cambios = E[(E.conjunto == "TEP-test") & (E.clase == "deriva")].id.tolist()

    def copia(ep, X, nid, escenario, var, k, clase):
        d = {kk: v for kk, v in ep.items() if kk != "X"}
        d.update(X=X, id=nid, escenario=escenario, var=var, k=k, clase=clase, inicio=T0,
                 id_base=ep["id"], subtipo_base=ep.get("subtipo", ""))
        return d

    for ep in normales:
        X0 = np.asarray(ep["X"], float)
        fin = int(ep["fin_entreno"])
        sd = X0[:fin].std(0)
        t = np.arange(len(X0))
        rampa = np.clip(t - T0, 0, None) / RAMPA
        for j in rng.choice(N_MEDICIONES, VARIABLES_POR_CORRIDA, replace=False):
            for k in MAGNITUDES:
                X = X0.copy()
                X[:, j] += k * sd[j] * rampa
                nuevos.append(copia(ep, X, f"{ep['id']}|deriva|v{j}|k{k:g}", "deriva_sensor", int(j), k, "falla"))
                X = X0.copy()
                X[:, j] += k * sd[j] * np.minimum(rampa, 1.0) * rng.standard_normal(len(X0))
                nuevos.append(copia(ep, X, f"{ep['id']}|ruido|v{j}|k{k:g}", "ruido_sensor", int(j), k, "falla"))
    for i in cambios:
        ep = eps[i]
        X0 = np.asarray(ep["X"], float)
        fin = int(ep["fin_entreno"])
        sd = X0[:fin].std(0)
        t = np.arange(len(X0))
        rampa = np.clip(t - int(ep["inicio"]), 0, None) / RAMPA
        nuevos.append(copia(ep, X0.copy(), f"{i}|control", "control_sin_falla", -1, 0.0, "deriva"))
        j = int(rng.integers(N_MEDICIONES))
        for k in MAGNITUDES:
            X = X0.copy()
            X[:, j] += k * sd[j] * rampa
            d = copia(ep, X, f"{i}|cambio+deriva|v{j}|k{k:g}", "cambio_mas_deriva", j, k, "falla")
            d["inicio"] = int(ep["inicio"])
            nuevos.append(d)
    return nuevos


# ==============================================================================
# Verificación de ajuste
# ==============================================================================
def ajuste_por_n(z: np.ndarray, pr: brp.Previas) -> np.ndarray:
    """A_n = max(log p(z_2:n|z_1,F), log p(z_2:n|z_1,D)) para n = 1..len(z)."""
    z = np.asarray(z, float)
    out = np.full(len(z), np.nan)
    if len(z) < 2:
        return out
    tbs = np.asarray(pr.grilla_tb, float)
    lm = brp_v2._log_marginal_previa_fija
    lf1 = lm(z[:1], np.array([1.0]), pr.m_beta, pr.v_beta, pr.sigma2_F, pr.rho)
    ld1 = np.logaddexp.reduce([lm(z[:1], np.array([1 - np.exp(-1 / tb)]), pr.m_gamma, pr.v_gamma, pr.sigma2_D,
                                  pr.rho) for tb in tbs])
    for n in range(2, len(z) + 1):
        j = np.arange(1, n + 1, dtype=float)
        lf = lm(z[:n], j, pr.m_beta, pr.v_beta, pr.sigma2_F, pr.rho) - lf1
        ld = np.logaddexp.reduce([lm(z[:n], 1 - np.exp(-j / tb), pr.m_gamma, pr.v_gamma, pr.sigma2_D, pr.rho)
                                  for tb in tbs]) - ld1
        out[n - 1] = max(lf, ld)
    return out


def residuo_por_n(z: np.ndarray, pr: brp.Previas) -> np.ndarray:
    """Q_n = min_H [ varianza residual del mejor ajuste de H / sigma2_H ] con los n primeros bloques.
    Valores grandes: ni la recta (falla) ni la transición suave (cambio) explican la irregularidad."""
    z = np.asarray(z, float)
    out = np.full(len(z), np.nan)
    for n in range(4, len(z) + 1):
        y = z[:n]
        j = np.arange(1, n + 1, dtype=float)

        def rss(x):
            A_ = np.column_stack([np.ones(n), x])
            c, *_ = np.linalg.lstsq(A_, y, rcond=None)
            return float(np.sum((y - A_ @ c) ** 2))
        vF = rss(j) / (n - 2) / pr.sigma2_F
        vD = min(rss(1 - np.exp(-j / tb)) for tb in brp.GRILLA_TB_BASE) / (n - 2) / pr.sigma2_D
        out[n - 1] = min(vF, vD)
    return out


# ==============================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="V4_corregida", choices=list(rc.VERSIONES))
    p.add_argument("--nucleos", type=int, default=-1)
    args = p.parse_args()
    t0 = time.time()
    sal = rc.DIR_REVISION / "pt3" / args.version
    sal.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    print(f"PT3, versión {args.version}. Cargando...")
    ctx = rc.cargar(args.version, verbose=False)
    eps = {e["id"]: e for e in pm.cargar_episodios()}
    nuevos = construir(eps, ctx.E)
    print(f"  {len(nuevos)} episodios de estrés construidos ({time.time() - t0:.0f} s)")

    from joblib import Parallel, delayed
    res = Parallel(n_jobs=args.nucleos, batch_size=8)(delayed(pm._procesar_estatico)(e, 0.90, True) for e in nuevos)
    print(f"  monitor estático simulado ({time.time() - t0:.0f} s)")
    info = pd.DataFrame([{k: e[k] for k in ("id", "escenario", "var", "k", "clase", "inicio", "id_base")}
                         for e in nuevos])
    m = pd.DataFrame([a for a, _, _ in res])
    reg = pd.DataFrame([f for _, fs, _ in res for f in fs])
    tray = {t["id"]: t for _, _, t in res}
    S_ = info.merge(m[["id", "tau0", "S", "L"]], on="id")
    S_["T"] = [len(e["X"]) for e in nuevos]
    S_["subtipo"] = np.where(S_.clase == "falla", "sensor", "control")
    S_["fuente"] = "TEP"
    S_["conjunto"] = "estres"

    # control: sin inyección deben reproducirse las alarmas de 04
    ctrl = S_[S_.escenario == "control_sin_falla"]
    orig = ctx.E.set_index("id").tau0
    iguales = bool((ctrl.tau0.to_numpy() == orig.loc[ctrl.id_base].to_numpy()).all())
    print(f"  CONTROL: alarmas de los cambios sin inyección idénticas a 04 = {iguales}")

    # --- evidencia con la calibración de TEP-entrenamiento ---------------------------
    pr = brp.replace(ctx.previas, rho=ctx.rho.get("TEP", 0.0))
    fun = brp_v2.trayectoria_log_bf_condicional if ctx.ajustes[0] else brp.trayectoria_log_bf
    n_max = ctx.lbf.shape[1]
    LBF = np.full((len(S_), n_max), np.nan)
    for k, i in enumerate(S_.id):
        z = np.asarray(tray[i]["z"], float)
        if len(z):
            l, _ = fun(z, pr)
            LBF[k, :len(l)] = l
    Eb = ctx.E.iloc[:ctx.n_base]
    ent = (Eb.conjunto == "TEP-train").to_numpy()
    Sb = Eb.S.to_numpy(float)
    okS = ent & ~np.isnan(Sb)
    kdeF = stats.gaussian_kde(Sb[okS & (Eb.clase == "falla").to_numpy()])
    kdeD = stats.gaussian_kde(Sb[okS & (Eb.clase == "deriva").to_numpy()])
    Sn = S_.S.to_numpy(float)
    lS = np.zeros(len(S_))
    mk = ~np.isnan(Sn)
    lS[mk] = np.clip(np.log(kdeF(Sn[mk]) + 1e-300) - np.log(kdeD(Sn[mk]) + 1e-300), -rc.LIMITE_LS, rc.LIMITE_LS)

    # --- decisiones por celda, con lo calibrado en TEP-entrenamiento -----------------
    adw = reg[reg.politica == "P4"].copy()
    adw["config"] = adw.valor.map(lambda v: f"{v:g}")
    tau = S_.tau0.to_numpy()
    filas = []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            acc = {"P0": np.where(tau < 0, "ninguna", "I")}
            _, cfg4 = ctx.ajustar_fija("P4", kappa, pi0)
            a4 = adw[adw.config == cfg4].set_index("id").accion
            acc["P4"] = a4.loc[S_.id].to_numpy()
            _, cfg5 = ctx.ajustar_fija("P5", kappa, pi0)
            s5 = float(cfg5)
            acc["P5"] = np.where(tau < 0, "ninguna", np.where(Sn > s5, "R", "I"))
            for q, omega in rc.OMEGA.items():
                _, (dL, dU) = ctx.ajustar_brp(q, kappa, pi0)
                a, _n = brp_v2.decidir(LBF, np.ones_like(LBF, dtype=bool), lS, ctx.previa(pi0), omega,
                                       1 / (1 + kappa), dL, dU, ctx.ajustes[2])
                acc[q] = np.where(tau < 0, "ninguna", np.where(a == 1, "I", "R"))
            for q, a in acc.items():
                for (esc, kk), g in S_.assign(a=a).groupby(["escenario", "k"]):
                    filas.append(dict(kappa=kappa, pi0=pi0, politica=q, escenario=esc, k=kk, n=len(g),
                                      intervenir=float((g.a == "I").mean()), reentrenar=float((g.a == "R").mean()),
                                      sin_alarma=float((g.a == "ninguna").mean())))
        print(f"    kappa = {kappa} listo ({time.time() - t0:.0f} s)")
    t = pd.DataFrame(filas)
    t.to_csv(sal / "estres_decisiones_por_celda.csv", index=False)
    res_m = (t.groupby(["escenario", "k", "politica"]).agg(reentrenar_medio=("reentrenar", "mean"),
                                                          reentrenar_max=("reentrenar", "max"),
                                                          intervenir_medio=("intervenir", "mean"),
                                                          sin_alarma=("sin_alarma", "mean")).reset_index())
    res_m.to_csv(sal / "estres_resumen.csv", index=False)
    base = t[(t.kappa == rc.KAPPA_BASE) & (t.pi0 == rc.PI0_BASE)]
    base.to_csv(sal / "estres_caso_base.csv", index=False)

    # --- verificación de ajuste ------------------------------------------------------
    # Dos estadísticos, calibrados en los episodios de ENTRENAMIENTO con alarma (mismo n):
    #   A_n (verosimilitud): se marca si cae por debajo del percentil 1;
    #   Q_n (residuo normalizado del mejor modelo): se marca si supera el percentil 99.
    def estad(ids, tr):
        a_, q_ = [], []
        for i in ids:
            a = ajuste_por_n(tr[i]["z"], pr)
            q = residuo_por_n(tr[i]["z"], pr)
            a_.append([a[n - 1] if len(a) >= n else np.nan for n in N_AJUSTE])
            q_.append([q[n - 1] if len(q) >= n else np.nan for n in N_AJUSTE])
        return (np.array(a_, float).reshape(-1, len(N_AJUSTE)), np.array(q_, float).reshape(-1, len(N_AJUSTE)))
    ids_ent = Eb.id[ent & (Eb.tau0 >= 0).to_numpy()]
    A_ent, Q_ent = estad(ids_ent, ctx.tray)
    uA = np.nanquantile(A_ent, CUANTIL_AJUSTE, axis=0)
    uQ = np.nanquantile(Q_ent, 1 - CUANTIL_AJUSTE, axis=0)

    def fila(nombre, a, q):
        d = dict(grupo=nombre, n_epis=len(a))
        for c, n in enumerate(N_AJUSTE):
            d[f"marca_verosimilitud_n{n}"] = float(np.nanmean(a[:, c] < uA[c])) if len(a) else np.nan
            d[f"marca_residuo_n{n}"] = float(np.nanmean(q[:, c] > uQ[c])) if len(q) else np.nan
        return d
    filas_a = [fila("TEP-train (referencia)", A_ent, Q_ent)]
    for (cj, cl), g in Eb[(Eb.tau0 >= 0) & Eb.conjunto.isin(["TEP-test", "3W"])].groupby(["conjunto", "clase"]):
        filas_a.append(fila(f"{cj} {cl}", *estad(g.id, ctx.tray)))
    for (esc, kk), g in S_[S_.tau0 >= 0].groupby(["escenario", "k"]):
        filas_a.append(fila(f"estrés {esc} k={kk:g}", *estad(g.id, tray)))
    aj = pd.DataFrame(filas_a)
    aj.to_csv(sal / "verificacion_ajuste.csv", index=False)
    pd.DataFrame(dict(n=list(N_AJUSTE), umbral_verosimilitud_p1=uA, umbral_residuo_p99=uQ)).to_csv(
        sal / "verificacion_ajuste_umbral.csv", index=False)

    det = S_.assign(alarma=S_.tau0 >= 0).groupby(["escenario", "k"]).alarma.mean().reset_index()
    det.to_csv(sal / "estres_deteccion.csv", index=False)
    print("\nDetección (proporción de episodios con alarma):")
    print(det.round(3).to_string(index=False))
    print(f"\nCaso base kappa={rc.KAPPA_BASE}, pi0={rc.PI0_BASE}: proporción de cada acción")
    print(base.pivot_table(index=["escenario", "k"], columns="politica", values="reentrenar").round(3).to_string())
    print("\nReentrenar (= enmascarar la falla de sensor) promediado sobre las 35 celdas:")
    print(res_m.pivot_table(index=["escenario", "k"], columns="politica", values="reentrenar_medio").round(3).to_string())
    print("\nPeor celda (máximo sobre las 35):")
    print(res_m.pivot_table(index=["escenario", "k"], columns="politica", values="reentrenar_max").round(3).to_string())
    print("\nVerificación de ajuste: proporción marcada para escalar (umbrales del entrenamiento):")
    print(aj.round(3).to_string(index=False))
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {sal}")


if __name__ == "__main__":
    main()
