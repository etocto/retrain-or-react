"""Paso 4 — Simula el monitoreo y las políticas de adaptación sobre cada episodio.

Para cada episodio de 01_datos/processed/episodios/ se ajusta un modelo PCA en la
ventana de entrenamiento (mismo modelo, misma regla de persistencia y mismo límite
inicial para todas las políticas) y se registra qué haría cada política ante la
primera alarma posterior al cambio.

Políticas (tabla 3 del manuscrito):
  P0  Estático ............... nunca actualiza; alarma -> intervenir (I)
  P1  Adaptar siempre ........ PCA recursivo sin congelar; alarma -> reentrenar (R)
  P2  Congelar en alarma ..... PCA recursivo (Li et al., 2000); alarma -> I
  P3  Ventana móvil N ........ MWPCA con horizonte N (Wang et al., 2005); alarma -> I
  P4  Reentreno por ADWIN .... si ADWIN detecta cambio en el SPE antes de la alarma -> R; si no, I
  P5  Umbral de contribución . se decide en 05 con el índice S (Anzai & Pinto, 2026)
  P6  BRP-T .................. se decide en 05 con la trayectoria del log SPE
  P7  BRP-TS ................. se decide en 05 con la trayectoria y S

Este script hace la parte costosa (simulación). Las políticas P5-P7 dependen del
costo κ y de umbrales que se calibran en entrenamiento: aquí solo se guardan sus
entradas (S, contribuciones y trayectoria de bloques z_j), y 05_evaluar.py decide.
Los parámetros de P1-P4 se simulan en una grilla; 05 elige el mejor en entrenamiento.

Regla común: las alarmas anteriores al cambio se registran como falsas alarmas
(para ARL0) y el monitoreo continúa; la decisión que se evalúa es la de la primera
alarma persistente que empieza en t >= inicio.

Uso:
    python 02_scripts/04_politicas.py                     # todo (TEP + 3W)
    python 02_scripts/04_politicas.py --muestra 5         # prueba rápida: 5 episodios por grupo
    python 02_scripts/04_politicas.py --solo 3w --nucleos 4

Salidas en 03_resultados/02_politicas/:
    episodios_meta.csv       una fila por episodio (L, a, límite, primera alarma, falsas alarmas...)
    registros_politicas.csv  una fila por episodio x política x parámetro
    trayectorias.joblib      entradas de P5-P7 por episodio (z_j, S, contribuciones)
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

DIR_EPISODIOS = cfg.DIR_PROCESADOS / "episodios"
DIR_SALIDA = cfg.DIR_RESULTADOS / "02_politicas"

# Horizonte máximo de diagnóstico: tiempo que una alarma puede quedar "en diagnóstico"
# antes de la decisión forzada. Es una decisión de la planta (como el tiempo de
# reacción de un plan de control), no un parámetro ajustado. Con él se fijan L y n_max.
HORIZONTE_H = {"TEP": 10.0, "3W": 4.0}      # horas
PERIODO_H = {"TEP": 0.05, "3W": 1 / 60}     # horas por muestra
N_BLOQUES = 20                              # bloques deseados dentro del horizonte
GRILLA_MU = (0.90, 0.97, 0.99)        # factor de olvido por actualización (P1, P2)
GRILLA_RETARDO = (1, 5, 20)           # horizonte N de P3, en bloques
GRILLA_DELTA = (0.002, 0.01, 0.05, 0.2)  # confianza de ADWIN (P4)
SEMILLA = 2026

CAMPOS_META = ("id", "fuente", "clase", "subtipo", "particion", "pliegue", "falla", "intensidad",
               "corrida", "setpoint", "t_rampa", "magnitud", "modo_destino", "t_transicion",
               "pozo", "evento", "clase_3w", "separacion_dias", "fin_entreno", "inicio")


def _fila(ep, politica, param, valor, accion, t_decision, t_alarma, act_post, falsas_pre, extra=None):
    f = dict(id=ep["id"], politica=politica, param=param, valor=valor, accion=accion,
             t_decision=int(t_decision), t_alarma=int(t_alarma), act_post=int(act_post),
             falsas_pre=int(falsas_pre))
    if extra:
        f.update(extra)
    return f


def procesar(ep: dict) -> tuple[dict, list[dict], dict]:
    X = np.asarray(ep["X"], dtype=float)
    T, fin, ini = len(X), int(ep["fin_entreno"]), int(ep["inicio"])
    normal = ep["clase"] == "normal"
    desde = T if normal else ini          # en episodios normales toda alarma es falsa
    r = mo.PERSISTENCIA

    # --- Modelo común (estático) ---------------------------------------------
    mod, spe_cv = mo.ajustar_calibrado(X[:fin])
    spe = mod.spe(X)
    logspe = np.log(np.maximum(spe, mo.EPS))
    excede = spe > mod.limite
    # Bloques: el horizonte de diagnóstico se divide en N_BLOQUES bloques de L muestras.
    # La autocorrelación que queda entre medias de bloque (rho) se estima en la
    # referencia normal (SPE fuera de muestra) y se modela en 05 con errores AR(1).
    H = int(round(HORIZONTE_H[ep["fuente"]] / PERIODO_H[ep["fuente"]]))
    L = int(np.ceil(H / N_BLOQUES))
    n_max = N_BLOQUES
    log_cv = np.log(np.maximum(spe_cv, mo.EPS))
    mu_ref, sd_ref = mo.referencia_bloques(log_cv, L)
    rho = mo.autocorrelacion_bloques(log_cv, L)
    tau = mo.primera_alarma(excede, desde, r)
    falsas0 = mo.contar_alarmas(excede, fin, desde, r)

    meta = {k: ep[k] for k in CAMPOS_META if k in ep}
    meta.update(T=T, p=X.shape[1], a=mod.a, limite=mod.limite, factor_limite=mod.factor, L=L, n_max=n_max,
                mu_ref=mu_ref, sd_ref=sd_ref, rho_bloques=rho,
                tau0=tau, n_monitoreo_pre=desde - fin, falsas_pre_P0=falsas0,
                frac_excede_pre=float(excede[fin:desde].mean()) if desde > fin else np.nan)

    filas = [_fila(ep, "P0", "-", np.nan, "I" if tau >= 0 else "ninguna", tau, tau, 0, falsas0)]

    # --- P1 y P2: PCA recursivo -------------------------------------------------
    for mu in GRILLA_MU:
        for pol, congelar in (("P1", False), ("P2", True)):
            s = mo.simular_recursivo(X, fin, L, mu, congelar, desde, r)
            t = s["t_alarma"]
            fp = mo.contar_alarmas(s["excede"], fin, ini if not normal else T, r)
            acc = ("R" if pol == "P1" else "I") if t >= 0 else "ninguna"
            filas.append(_fila(ep, pol, "mu", mu, acc, t, t, s["act_post"], fp))

    # --- P3: ventana móvil con horizonte N ----------------------------------------
    for k in GRILLA_RETARDO:
        s = mo.simular_ventana(X, fin, L, k * L, fin, desde, r)
        t = s["t_alarma"]
        fp = mo.contar_alarmas(s["excede"], fin, ini if not normal else T, r)
        filas.append(_fila(ep, "P3", "N_bloques", k, "I" if t >= 0 else "ninguna", t, t, s["act_post"], fp))

    # --- P4: ADWIN sobre el SPE del modelo estático ------------------------------
    t_corte = T if tau < 0 else tau + 1       # detecciones posteriores a la alarma no cambian la decisión
    for d in GRILLA_DELTA:
        det = mo.detecciones_adwin(spe[:t_corte], fin, d)
        pre = int(np.sum(det < desde))
        post = det[det >= desde]
        t_adw = int(post[0]) if post.size else -1
        if t_adw >= 0 and (tau < 0 or t_adw < tau):
            acc, t_dec = "R", t_adw
        elif tau >= 0:
            acc, t_dec = "I", tau
        else:
            acc, t_dec = "ninguna", -1
        filas.append(_fila(ep, "P4", "delta", d, acc, t_dec, tau, 0, falsas0,
                           extra=dict(adwin_pre=pre, t_adwin=t_adw)))

    # --- Entradas de P5-P7 (se deciden en 05) -------------------------------------
    tray = dict(id=ep["id"], L=L, n_max=n_max, rho=rho, tau=tau, mu_ref=mu_ref, sd_ref=sd_ref,
                z=np.empty(0, np.float32), contrib=None, S=np.nan, columnas=list(ep["columnas"]))
    if tau >= 0:
        ref = mo.referencia_nnv(mod, X, spe, fin, tau - r + 1)
        c = mo.contribuciones_nnv(mod, X[tau - r + 1:tau + 1], ref)
        b = mo.medias_bloque(logspe[tau + 1:], L)[:n_max]
        tray.update(z=((b - mu_ref) / sd_ref).astype(np.float32), contrib=c.astype(np.float32),
                    S=mo.indice_dispersion(c))
    meta.update(S=tray["S"], n_bloques=len(tray["z"]))
    return meta, filas, tray


def _muestra(eps: list[dict], n: int) -> list[dict]:
    """n episodios por (fuente, clase, subtipo, partición), con semilla fija."""
    rng = np.random.default_rng(SEMILLA)
    grupos: dict[tuple, list[int]] = {}
    for i, e in enumerate(eps):
        grupos.setdefault((e["fuente"], e["clase"], e["subtipo"], e["particion"]), []).append(i)
    sel = sorted(j for idx in grupos.values() for j in rng.permutation(idx)[:n])
    return [eps[j] for j in sel]


def main() -> None:
    import joblib
    from joblib import Parallel, delayed

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solo", choices=["tep", "3w"], default=None)
    p.add_argument("--muestra", type=int, default=0, help="episodios por grupo (0 = todos)")
    p.add_argument("--nucleos", type=int, default=-1, help="procesos en paralelo (-1 = todos)")
    p.add_argument("--salida", type=Path, default=DIR_SALIDA)
    args = p.parse_args()

    eps: list[dict] = []
    for fuente in ("tep", "3w"):
        if args.solo in (None, fuente):
            ruta = DIR_EPISODIOS / f"episodios_{fuente}.joblib"
            if not ruta.exists():
                sys.exit(f"No encuentro {ruta}. Corre antes: python 02_scripts/03_preparar_episodios.py")
            eps += joblib.load(ruta)
    if args.muestra:
        eps = _muestra(eps, args.muestra)
    print(f"{len(eps)} episodios. Simulando políticas P0-P4 y entradas de P5-P7...")

    t0 = time.time()
    res = Parallel(n_jobs=args.nucleos, verbose=5, batch_size=4)(delayed(procesar)(e) for e in eps)
    meta = pd.DataFrame([m for m, _, _ in res])
    reg = pd.DataFrame([f for _, fs, _ in res for f in fs])
    tray = {t["id"]: t for _, _, t in res}

    args.salida.mkdir(parents=True, exist_ok=True)
    sufijo = "" if not args.muestra else f"_muestra{args.muestra}"
    meta.to_csv(args.salida / f"episodios_meta{sufijo}.csv", index=False)
    reg.to_csv(args.salida / f"registros_politicas{sufijo}.csv", index=False)
    joblib.dump(tray, args.salida / f"trayectorias{sufijo}.joblib", compress=3)

    # --- Resumen en pantalla ------------------------------------------------------
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {args.salida}")
    m = meta[meta.clase != "normal"]
    print("\nDetección con el modelo estático (P0): % de episodios con alarma tras el cambio")
    print((m.assign(detectado=m.tau0 >= 0).groupby(["fuente", "clase", "subtipo"]).detectado.mean() * 100)
          .round(1).to_string())
    pre = meta[meta.n_monitoreo_pre > 0]
    arl = pre.n_monitoreo_pre.sum() / max(pre.falsas_pre_P0.sum(), 1)
    print(f"\nFalsas alarmas antes del cambio (P0): {int(pre.falsas_pre_P0.sum())} en "
          f"{int(pre.n_monitoreo_pre.sum())} muestras  ->  ARL0 ≈ {arl:.0f} muestras")
    r = reg.merge(meta[["id", "fuente", "clase"]], on="id")
    r = r[r.clase != "normal"]
    print("\nAcción tomada por política (% de episodios), por clase real:")
    tabla = (r.groupby(["fuente", "clase", "politica"]).accion.value_counts(normalize=True)
             .unstack(fill_value=0) * 100).round(1)
    print(tabla.to_string())


if __name__ == "__main__":
    main()
