"""Revisión JPC — A3: la capa de decisión sobre un monitor NO lineal (kernel PCA).

Monitor KPCA (Lee, Yoo, Choi, Vanrolleghem & Lee, 2004, Chem. Eng. Sci. 59:223-234):
  - datos estandarizados con la media y la desviación de la ventana de entrenamiento (sec. 3.1.1, paso 1)
  - kernel gaussiano k(x, y) = exp(-||x - y||^2 / c) con c = 10 m sigma^2 (sec. 3.1.2; sigma^2 = 1 tras
    estandarizar, m = número de variables)
  - centrado en el espacio de características: K~ = K - 1_N K - K 1_N + 1_N K 1_N (ec. 22) y
    k~_t = k_t - 1_t K - k_t 1_N + 1_t K 1_N (ec. 24)
  - autovectores alpha_k normalizados para que v_k tenga norma 1 (mu_k ||alpha_k||^2 = 1, con mu_k
    autovalor de K~); puntajes t_k = sum_i alpha_i^k k~(x_i, x) (ec. 23 y 25)
  - número de componentes p por la regla del autovalor promedio (sec. 3.1.2)
  - SPE en el espacio de características: SPE = sum_{j<=n} t_j^2 - sum_{j<=p} t_j^2, n = componentes con
    autovalor no nulo (ec. 20)                                                      -> monitor 'kpca_lee'
  - variante de sensibilidad (identidad exacta, no está en Lee et al.): ||Phi~(x)||^2 = k~(x, x), de modo
    que SPE = k~(x, x) - sum_{j<=p} t_j^2 incluye la parte de Phi~(x) fuera del espacio generado por los
    datos de entrenamiento                                                           -> monitor 'kpca_exacta'
Lo que NO cambia respecto del monitor PCA (para que la comparación aísle el monitor):
  - límite de control: cuantil 0.99 del SPE fuera de muestra en 5 pliegues contiguos (monitoreo.py);
    Lee et al. usan g chi^2_h, que con datos autocorrelacionados resulta estrecho (mismo motivo que en PCA)
  - persistencia r = 3, horizonte y bloques L, n_max = 20; z_j = bloques de log SPE estandarizados con la
    referencia fuera de muestra; ADWIN (P4) sobre el SPE del monitor
  - el índice S (contribuciones NNV) NO está definido para KPCA (no hay mapa de reconstrucción en el
    espacio de entrada), así que solo se evalúa la capa con evidencia temporal (BRP-T, P6); P5 y P7 no.
Con 3W, si la ventana de entrenamiento supera N_KERNEL muestras se submuestrea uniformemente para el
kernel (práctica habitual; el TEP usa sus 400 muestras completas).

Control incorporado: con --control, la misma función con el monitor PCA reproduce las alarmas y las
trayectorias de 04_politicas.py (debe dar alarmas idénticas y diferencia en z ~ 1e-6 o menos).

Compara, en TEP-prueba y en el 3W, mapa de 35 celdas (kappa x pi0):
  monitor KPCA:  P0 (estático), PR (reentrenar en cada alarma), P4 (ADWIN), P6 (BRP-T)
  monitor PCA:   P0, PR, P4, P5, P6, P7 (V4 corregida, ya calculados)

Uso:
    python 02_scripts/14_a3_kpca.py                      # kpca_lee + kpca_exacta, TEP y 3W, con ADWIN
    python 02_scripts/14_a3_kpca.py --control            # además, control de reproducción con PCA
    python 02_scripts/14_a3_kpca.py --muestra 3 --sin-adwin   # prueba rápida
Salidas en 03_resultados/05_revision/a3_kpca/.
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
import monitoreo as mo  # noqa: E402
import revision_comun as rc  # noqa: E402

pol = importlib.import_module("04_politicas")
# Horizonte del CSTR (B1): 200 min de diagnóstico, muestreo 1 min. Se fija aquí, a nivel de módulo, para
# que también lo vean los procesos paralelos (que importan este módulo, no el script que los llama).
pol.HORIZONTE_H.setdefault("CSTR", 200 / 60)
pol.PERIODO_H.setdefault("CSTR", 1 / 60)
rc.PERIODO_H.setdefault("CSTR", 1 / 60)


def procesar_04(ep: dict):
    """04_politicas.procesar (monitor PCA, todas las políticas) con el horizonte del CSTR disponible."""
    return pol.procesar(ep)

DIR_SAL = rc.DIR_REVISION / "a3_kpca"
DIR_EPISODIOS = cfg.DIR_PROCESADOS / "episodios"
R_ANCHO = 10.0          # c = R_ANCHO * m * sigma^2 (Lee et al., 2004)
N_KERNEL = 1500         # tope de muestras para el kernel (solo afecta al 3W)
TOL_AUTOVALOR = 1e-10   # autovalores relativos menores se tratan como nulos
MONITORES = ("kpca_lee", "kpca_exacta")
SEMILLA = 2026


# ==============================================================================
# Modelo KPCA
# ==============================================================================
class ModeloKPCA:
    def __init__(self, X: np.ndarray, spe: str = "lee"):
        X = np.asarray(X, dtype=float)
        if len(X) > N_KERNEL:
            X = X[np.linspace(0, len(X) - 1, N_KERNEL).round().astype(int)]
        self.media = X.mean(0)
        d = X.std(0, ddof=1)
        d[d < 1e-9] = 1.0
        self.desv = d
        Z = (X - self.media) / self.desv
        self.Z = Z
        N, m = Z.shape
        self.c = R_ANCHO * m
        K = self._kernel(Z)
        self.K_col = K.mean(0)                  # (1/N) sum_i K_ij
        self.K_tot = K.mean()
        Kc = K - self.K_col[None, :] - self.K_col[:, None] + self.K_tot
        w, A = np.linalg.eigh((Kc + Kc.T) / 2)
        orden = np.argsort(w)[::-1]
        w, A = w[orden], A[:, orden]
        nz = w > TOL_AUTOVALOR * max(w[0], 1e-300)
        w, A = w[nz], A[:, nz]
        self.alpha = A / np.sqrt(w)[None, :]    # mu_k ||alpha_k||^2 = 1  ->  ||v_k|| = 1
        lam = w / N                             # autovalores de la covarianza en F
        self.p = int(max(1, min(np.sum(lam > lam.mean()), len(lam) - 1)))
        self.n = len(lam)
        self.spe_tipo = spe

    def _kernel(self, Za: np.ndarray, Zb: np.ndarray | None = None) -> np.ndarray:
        Zb = Za if Zb is None else Zb
        d2 = (Za ** 2).sum(1)[:, None] + (Zb ** 2).sum(1)[None, :] - 2 * Za @ Zb.T
        return np.exp(-np.clip(d2, 0, None) / self.c)

    def spe(self, X: np.ndarray, lote: int = 2000) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X))
        for i in range(0, len(X), lote):
            Z = (X[i:i + lote] - self.media) / self.desv
            kt = self._kernel(Z, self.Z)
            kt_c = kt - self.K_col[None, :] - kt.mean(1)[:, None] + self.K_tot
            T = kt_c @ self.alpha
            t2p = (T[:, :self.p] ** 2).sum(1)
            if self.spe_tipo == "lee":
                out[i:i + lote] = (T ** 2).sum(1) - t2p                 # ec. (20) de Lee et al.
            else:
                kxx = 1.0 - 2.0 * kt.mean(1) + self.K_tot               # k~(x, x) con k(x, x) = 1
                out[i:i + lote] = kxx - t2p
        return np.maximum(out, mo.EPS)


def ajustar_kpca(X: np.ndarray, spe: str, k: int = 5, alfa: float = mo.ALFA):
    """Modelo KPCA con límite empírico (cuantil 1-alfa del SPE en k pliegues contiguos), como en PCA."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    cortes = np.linspace(0, n, k + 1).astype(int)
    cv = np.empty(n)
    for i in range(k):
        ent = np.r_[0:cortes[i], cortes[i + 1]:n]
        cv[cortes[i]:cortes[i + 1]] = ModeloKPCA(X[ent], spe).spe(X[cortes[i]:cortes[i + 1]])
    mod = ModeloKPCA(X, spe)
    mod.limite = float(np.quantile(cv, 1 - alfa))
    return mod, cv


# ==============================================================================
# Parte estática (P0, P4 y entradas de P6) con cualquier monitor
# ==============================================================================
def procesar(ep: dict, monitor: str, con_adwin: bool):
    X = np.asarray(ep["X"], dtype=float)
    T, fin, ini = len(X), int(ep["fin_entreno"]), int(ep["inicio"])
    desde = T if ep["clase"] == "normal" else ini
    r = mo.PERSISTENCIA
    if monitor == "pca":
        mod, spe_cv = mo.ajustar_calibrado(X[:fin])
        a = mod.a
    else:
        mod, spe_cv = ajustar_kpca(X[:fin], "lee" if monitor == "kpca_lee" else "exacta")
        a = mod.p
    spe = mod.spe(X)
    logspe = np.log(np.maximum(spe, mo.EPS))
    excede = spe > mod.limite
    H = int(round(pol.HORIZONTE_H[ep["fuente"]] / pol.PERIODO_H[ep["fuente"]]))
    L = int(np.ceil(H / pol.N_BLOQUES))
    log_cv = np.log(np.maximum(spe_cv, mo.EPS))
    mu_ref, sd_ref = mo.referencia_bloques(log_cv, L)
    rho = mo.autocorrelacion_bloques(log_cv, L)
    tau = mo.primera_alarma(excede, desde, r)
    falsas0 = mo.contar_alarmas(excede, fin, desde, r)
    filas = [dict(id=ep["id"], politica="P0", param="-", valor=np.nan, accion="I" if tau >= 0 else "ninguna",
                  t_decision=int(tau), t_alarma=int(tau), act_post=0, falsas_pre=int(falsas0))]
    if con_adwin:
        t_corte = T if tau < 0 else tau + 1
        for d in pol.GRILLA_DELTA:
            det = mo.detecciones_adwin(spe[:t_corte], fin, d)
            post = det[det >= desde]
            t_adw = int(post[0]) if post.size else -1
            if t_adw >= 0 and (tau < 0 or t_adw < tau):
                acc, t_dec = "R", t_adw
            elif tau >= 0:
                acc, t_dec = "I", tau
            else:
                acc, t_dec = "ninguna", -1
            filas.append(dict(id=ep["id"], politica="P4", param="delta", valor=d, accion=acc,
                              t_decision=int(t_dec), t_alarma=int(tau), act_post=0, falsas_pre=int(falsas0)))
    tray = dict(id=ep["id"], L=L, n_max=pol.N_BLOQUES, rho=rho, tau=tau, mu_ref=mu_ref, sd_ref=sd_ref,
                z=np.empty(0, np.float32), contrib=None, S=np.nan, columnas=list(ep["columnas"]))
    if tau >= 0:
        b = mo.medias_bloque(logspe[tau + 1:], L)[:pol.N_BLOQUES]
        tray["z"] = ((b - mu_ref) / sd_ref).astype(np.float32)
    meta = dict(id=ep["id"], a=a, limite=mod.limite, L=L, n_max=pol.N_BLOQUES, mu_ref=mu_ref, sd_ref=sd_ref,
                rho_bloques=rho, tau0=tau, S=np.nan, n_bloques=len(tray["z"]), n_monitoreo_pre=desde - fin,
                falsas_pre_P0=falsas0, frac_excede_pre=float(excede[fin:desde].mean()) if desde > fin else np.nan)
    return meta, filas, tray


def simular(eps: list[dict], meta_orig: pd.DataFrame, monitor: str, con_adwin: bool, nucleos: int):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=nucleos, batch_size=8)(delayed(procesar)(e, monitor, con_adwin) for e in eps)
    m = pd.DataFrame([a for a, _, _ in res]).set_index("id")
    reg = pd.DataFrame([f for _, fs, _ in res for f in fs])
    tray = {t["id"]: t for _, _, t in res}
    meta = meta_orig.set_index("id").loc[m.index].copy()
    for c in m.columns:
        meta[c] = m[c]
    return meta.reset_index(), reg, tray


# ==============================================================================
# Evaluación
# ==============================================================================
def decisiones(ctx: rc.Contexto, politicas: list[str], kappa: float, pi0: float) -> dict:
    out = {}
    for q in politicas:
        d = ctx.ajustar_brp(q, kappa, pi0)[0] if q in rc.OMEGA else ctx.ajustar_fija(q, kappa, pi0)[0]
        out[q] = d
    return out


def mapa(ctx_pca: rc.Contexto, ctxs: dict, conjuntos: tuple, con_adwin: bool = True) -> pd.DataFrame:
    filas = []
    p4 = ["P4"] if con_adwin else []
    for kappa in rc.KAPPAS:
        for pi0 in rc.PI0S:
            fuentes = {"PCA": (ctx_pca, ["P0", "PR"] + p4 + ["P5", "P6", "P7"])}
            fuentes.update({k: (c, ["P0", "PR"] + p4 + ["P6"]) for k, c in ctxs.items()})
            for mon, (ctx, pols) in fuentes.items():
                for q, d in decisiones(ctx, pols, kappa, pi0).items():
                    for cj in conjuntos:
                        g = d[d.conjunto == cj]
                        if len(g) == 0:
                            continue
                        filas.append(dict(kappa=kappa, pi0=pi0, conjunto=cj, monitor=mon, politica=q,
                                          etiqueta=f"{q}|{mon}", **rc.metricas(g, g.costo.to_numpy(), pi0)))
        print(f"    kappa = {kappa} listo")
    return pd.DataFrame(filas)


def robustez(res: pd.DataFrame) -> pd.DataFrame:
    """Arrepentimiento: (a) dentro de cada monitor (monitor común) y (b) frente a todas las variantes."""
    filas = []
    for cj, g in res.groupby("conjunto"):
        t = g.pivot_table(index=["kappa", "pi0"], columns="etiqueta", values="J")
        for alcance in ["por_monitor", "todas"]:
            for mon in sorted(g.monitor.unique()):
                cols = [c for c in t.columns if c.endswith(f"|{mon}")]
                if alcance == "todas":
                    base = t
                else:
                    base = t[cols]
                aa = base.div(base.min(axis=1), axis=0) - 1
                gan = base.idxmin(axis=1)
                for c in cols:
                    filas.append(dict(conjunto=cj, alcance=alcance, monitor=mon, politica=c.split("|")[0],
                                      arrep_max=float(aa[c].max()), arrep_medio=float(aa[c].mean()),
                                      celdas_ganadas=int((gan == c).sum())))
    return pd.DataFrame(filas).drop_duplicates()


def deteccion_y_auc(ctx: rc.Contexto, monitor: str, fuente: str) -> pd.DataFrame:
    E = ctx.E.iloc[:ctx.n_base]
    LB = ctx.lbf[:ctx.n_base]
    meta = ctx.meta[ctx.meta.fuente == fuente]
    prueba = (E.conjunto == f"{fuente}-test").to_numpy() if fuente != "3W" else (E.conjunto == "3W").to_numpy()
    filas = []
    dm = prueba & (E.clase == "deriva").to_numpy() & (E.tau0 >= 0).to_numpy()
    for st in sorted(E.subtipo[prueba & (E.clase == "falla").to_numpy()].unique()):
        sel = prueba & (E.clase == "falla").to_numpy() & (E.subtipo == st).to_numpy()
        fm = sel & (E.tau0 >= 0).to_numpy()
        fila = dict(monitor=monitor, fuente=fuente, falla=st, n=int(sel.sum()),
                    deteccion_fallas=float((E.tau0[sel] >= 0).mean()),
                    deteccion_cambios=float((E.tau0[prueba & (E.clase == "deriva").to_numpy()] >= 0).mean()))
        for n in (5, 10, 20):
            fila[f"auc_n{n}"] = rc.auc(LB[fm, n - 1], LB[dm, n - 1])
        filas.append(fila)
    pre = meta[meta.n_monitoreo_pre > 0]
    arl = pre.n_monitoreo_pre.sum() / max(pre.falsas_pre_P0.sum(), 1) * rc.PERIODO_H[fuente]
    filas.append(dict(monitor=monitor, fuente=fuente, falla="ARL0_h", n=int(pre.falsas_pre_P0.sum()),
                      deteccion_fallas=float(arl)))
    filas.append(dict(monitor=monitor, fuente=fuente, falla="componentes_mediana", n=int(len(meta)),
                      deteccion_fallas=float(meta.a.median())))
    return pd.DataFrame(filas)


def cargar_episodios(fuentes: tuple, muestra: int) -> list[dict]:
    import joblib
    eps = []
    for f in fuentes:
        eps += joblib.load(DIR_EPISODIOS / f"episodios_{f.lower()}.joblib")
    if muestra:
        eps = pol._muestra(eps, muestra)
    return eps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--muestra", type=int, default=0, help="episodios por grupo (0 = todos)")
    p.add_argument("--sin-adwin", action="store_true")
    p.add_argument("--control", action="store_true", help="reproduce 04 con el monitor PCA")
    p.add_argument("--monitores", nargs="+", default=list(MONITORES), choices=list(MONITORES))
    p.add_argument("--nucleos", type=int, default=-1)
    args = p.parse_args()
    t0 = time.time()
    DIR_SAL.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    print("A3: monitor PCA de referencia (V4_corregida)...")
    ctx_pca = rc.cargar("V4_corregida", verbose=False)
    meta_orig = ctx_pca.meta
    eps = cargar_episodios(("TEP", "3W"), args.muestra)
    ids = {e["id"] for e in eps}
    if args.muestra:     # la referencia PCA se restringe a la misma muestra
        ctx_pca = rc.cargar("V4_corregida", meta=meta_orig[meta_orig.id.isin(ids)].reset_index(drop=True),
                            reg=ctx_pca.reg[ctx_pca.reg.id.isin(ids)], tray=ctx_pca.tray, verbose=False)
    print(f"  {len(eps)} episodios ({time.time() - t0:.0f} s)")

    if args.control:
        print("  control: monitor PCA con esta misma función (sin ADWIN)...")
        m, _, tr = simular(eps, meta_orig, "pca", False, args.nucleos)
        o = meta_orig.set_index("id").loc[m.id]
        dz = max((float(np.max(np.abs(np.asarray(tr[i]["z"], float) - np.asarray(ctx_pca.tray[i]["z"], float))))
                  if len(tr[i]["z"]) and len(tr[i]["z"]) == len(ctx_pca.tray[i]["z"]) else 0.0) for i in m.id)
        ok = bool((o.tau0.to_numpy() == m.tau0.to_numpy()).all())
        pd.DataFrame([dict(alarmas_identicas=ok, max_dif_z=dz)]).to_csv(DIR_SAL / "a3_control_pca.csv", index=False)
        print(f"  CONTROL: alarmas idénticas a 04 = {ok}; diferencia máxima en z = {dz:.2e}")

    ctxs = {}
    for mon in args.monitores:
        t1 = time.time()
        meta, reg, tray = simular(eps, meta_orig, mon, not args.sin_adwin, args.nucleos)
        meta.to_csv(DIR_SAL / f"meta_{mon}.csv", index=False)
        ctxs[mon] = rc.cargar("V4_corregida", meta=meta, reg=reg, tray=tray, verbose=False)
        print(f"  monitor {mon}: listo ({time.time() - t1:.0f} s); componentes (mediana) TEP = "
              f"{int(meta[meta.fuente == 'TEP'].a.median())}")

    det = pd.concat([deteccion_y_auc(c, k, f) for k, c in [("PCA", ctx_pca), *ctxs.items()] for f in ("TEP", "3W")
                     if (c.meta.fuente == f).any()], ignore_index=True)
    det.to_csv(DIR_SAL / "a3_deteccion_auc.csv", index=False)

    print("  mapa de 35 celdas...")
    res = mapa(ctx_pca, ctxs, ("TEP-test", "3W"), con_adwin=not args.sin_adwin)
    res.to_csv(DIR_SAL / "a3_resultados_por_celda.csv", index=False)
    rob = robustez(res)
    rob.to_csv(DIR_SAL / "a3_robustez.csv", index=False)
    base = res[(res.kappa == rc.KAPPA_BASE) & (res.pi0 == rc.PI0_BASE)]
    base.to_csv(DIR_SAL / "a3_celda_base.csv", index=False)

    print("\nDetección, ARL0 y AUC del log BF (falla de cada subtipo frente a cambios legítimos detectados):")
    print(det.round(3).to_string(index=False))
    print("\nRobustez (peor caso / media del arrepentimiento, celdas ganadas):")
    print(rob.pivot_table(index=["conjunto", "alcance", "monitor", "politica"],
                          values=["arrep_max", "arrep_medio", "celdas_ganadas"]).round(4).to_string())
    print(f"\nCelda base (kappa = {rc.KAPPA_BASE}, pi0 = {rc.PI0_BASE}):")
    print(base[["conjunto", "monitor", "politica", "J", "enmascaramiento", "interv_falsa", "retardo_h"]]
          .round(4).to_string(index=False))
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {DIR_SAL}")


if __name__ == "__main__":
    main()
