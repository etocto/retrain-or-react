"""Paso 3 — Convierte el TEP extendido y el 3W en episodios homogéneos.

Cada episodio es un diccionario con:
    X            matriz (T, p) float32 de variables de proceso
    columnas     nombres de las p variables
    fin_entreno  índice donde termina la ventana de entrenamiento del modelo
    inicio       índice donde empieza el cambio (falla o deriva legítima)
    clase        'falla' | 'deriva' | 'normal'
    subtipo      'abrupta' | 'gradual' | 'valvula'
    fuente       'TEP' | '3W'
    particion    'train' | 'val' | 'test'  (3W completo es 'test': prueba de
                 transferencia sin reajuste; 'pliegue' 0..4 agrupa por pozo)
    ... y metadatos propios de cada fuente (falla, intensidad, pozo, etc.)

Particiones sin fuga de información:
  - TEP, fallas: por corrida (semilla). Corridas 1-15 entrenamiento, 16-20
    validación, 21-30 prueba, iguales para todas las fallas.
  - TEP, cambios de set-point: por variable manipulada (SP). Una misma
    variable nunca aparece en dos particiones.
  - TEP, transiciones: por modo de destino.
  - 3W: por pozo (5 pliegues). Un pozo nunca aparece en dos pliegues.

Uso:
    python 02_scripts/03_preparar_episodios.py
    python 02_scripts/03_preparar_episodios.py --solo tep      # o --solo 3w

Salidas en 01_datos/processed/episodios/:
    episodios_tep.joblib, episodios_3w.joblib, episodios_resumen.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402

DIR_EPISODIOS = cfg.DIR_PROCESADOS / "episodios"
SEMILLA = 2026

# --- TEP -----------------------------------------------------------------------
FIN_ENTRENO_TEP = 400           # 20 h de operación normal para entrenar el modelo
SUBTIPO_FALLA_TEP = {1: "abrupta", 2: "abrupta", 4: "abrupta", 5: "abrupta", 7: "abrupta",
                     13: "gradual", 14: "valvula"}

# --- 3W ------------------------------------------------------------------------
PASO_3W = "60s"                 # 3W se registra a 1 Hz; se promedia por minuto
MIN_PREFIJO_H = 2.0             # horas normales mínimas antes del evento
MIN_TRANSITORIO_H = 1.0         # horas mínimas de transitorio de falla
MIN_VARIABLES = 6               # variables útiles mínimas
FRAC_UTIL = 0.9                 # fracción mínima de datos presentes en la ventana de referencia
FRAC_ENTRENO = 0.7              # fracción del tramo normal usada para entrenar
BRECHA_CADENA_H = 1.0           # instancias normales a <= 1 h forman una cadena continua
MIN_CADENA_H = 24.0             # duración mínima de un tramo normal para el brazo de deriva
MIN_SEPARACION_DIAS = 30        # separación mínima entre tramo de referencia y tramo evaluado
MAX_EVAL_H = 48.0               # se evalúan como máximo 48 h del tramo posterior
N_PLIEGUES_3W = 5


# ==============================================================================
# TEP
# ==============================================================================
def _particion_por_indice(ids: list[int], orden: dict[str, int]) -> dict[int, str]:
    """Asigna particiones a una lista de identificadores de grupo con una
    permutación fija (semilla), respetando los tamaños de `orden`."""
    rng = np.random.default_rng(SEMILLA)
    perm = list(rng.permutation(sorted(ids)))
    salida, i = {}, 0
    for nombre, n in orden.items():
        for g in perm[i:i + n]:
            salida[int(g)] = nombre
        i += n
    return salida


def episodios_tep() -> list[dict]:
    import json

    origen = cfg.DIR_TEP_PROC
    if not origen.exists():
        sys.exit(f"No encuentro {origen}. Corre antes: python 02_scripts/02_tep.py extraer --modo 1")
    etiquetas = json.loads((origen / "etiquetas_variables.json").read_text(encoding="utf-8"))["Processdata_Labels"]
    cols = cfg.COLUMNAS_TEP
    nombres = [f"{i:02d}_{etiquetas[i]}" for i in cols]
    eps: list[dict] = []

    # Fallas: partición por número de corrida (semilla)
    def part_corrida(r: int) -> str:
        return "train" if r <= 15 else ("val" if r <= 20 else "test")

    for f in sorted(origen.glob("falla_mode1_idv*_int*.npz")):
        d = np.load(f)
        idv, inten = int(d["idv"]), int(d["intensidad"])
        for k, r in enumerate(d["corridas"]):
            eps.append(dict(X=d["X"][k][:, cols].astype(np.float32), columnas=nombres,
                            fin_entreno=FIN_ENTRENO_TEP, inicio=cfg.MUESTRA_CAMBIO_TEP,
                            clase="falla", subtipo=SUBTIPO_FALLA_TEP.get(idv, "otra"), fuente="TEP",
                            particion=part_corrida(int(r)), falla=idv, intensidad=inten, corrida=int(r),
                            id=f"TEP_IDV{idv:02d}_int{inten:03d}_r{int(r):03d}"))

    # Cambios de set-point: partición por variable manipulada
    archivos_sp = sorted(origen.glob("setpoint_mode1_sp*.npz"))
    sps = [int(np.load(f)["setpoint"]) for f in archivos_sp]
    part_sp = _particion_por_indice(sps, {"train": 6, "val": 2, "test": 4})
    for f in archivos_sp:
        d = np.load(f)
        sp = int(d["setpoint"])
        for k in range(d["X"].shape[0]):
            mag, rampa = int(d["magnitud_pct"][k]), int(d["t_rampa"][k])
            clase = "normal" if mag == 100 else "deriva"
            eps.append(dict(X=d["X"][k][:, cols].astype(np.float32), columnas=nombres,
                            fin_entreno=FIN_ENTRENO_TEP, inicio=cfg.MUESTRA_CAMBIO_TEP,
                            clase=clase, fuente="TEP",
                            subtipo=("ninguno" if clase == "normal" else ("abrupta" if rampa == 0 else "gradual")),
                            particion=part_sp[sp], setpoint=sp, t_rampa=rampa, magnitud=mag,
                            id=f"TEP_SP{sp:02d}_r{rampa:02d}_m{mag:03d}"))

    # Transiciones de modo: partición por modo de destino
    d = np.load(origen / "transicion_mode1.npz")
    destinos = sorted(set(int(x) for x in d["modo_destino"]))
    part_tr = _particion_por_indice(destinos, {"train": 2, "val": 1, "test": 2})
    for k in range(d["X"].shape[0]):
        dest, tt = int(d["modo_destino"][k]), int(d["t_transicion"][k])
        eps.append(dict(X=d["X"][k][:, cols].astype(np.float32), columnas=nombres,
                        fin_entreno=FIN_ENTRENO_TEP, inicio=cfg.MUESTRA_CAMBIO_TEP,
                        clase="deriva", subtipo="gradual", fuente="TEP", particion=part_tr[dest],
                        modo_destino=dest, t_transicion=tt, id=f"TEP_M1toM{dest}_TT{tt:02d}"))
    return eps


# ==============================================================================
# 3W
# ==============================================================================
def _pliegue_pozo(pozo: str) -> int:
    return int(hashlib.md5(pozo.encode()).hexdigest(), 16) % N_PLIEGUES_3W


LIMITE_FISICO = 1e10            # |valor| mayor = valor centinela del sensor (p. ej. 1.7e38) -> NaN


def _leer_3w(ruta: Path) -> pd.DataFrame:
    df = pd.read_parquet(ruta).sort_index()
    df.index = pd.to_datetime(df.index)
    num = [c for c in _variables_proceso(df)]
    v = df[num].astype(np.float64)
    df[num] = v.where(np.isfinite(v) & (v.abs() < LIMITE_FISICO))
    return df


def _variables_proceso(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in cfg.COLUMNAS_ETIQUETA and not c.startswith(cfg.PREFIJOS_ESTADO)]


def _utiles(ref: pd.DataFrame) -> list[str]:
    """Variables presentes en >= FRAC_UTIL de la ventana de referencia y no congeladas."""
    out = []
    for c in ref.columns:
        s = ref[c]
        if s.notna().mean() >= FRAC_UTIL and s.dropna().std() > 1e-9:
            out.append(c)
    return out


def _limpiar(df: pd.DataFrame) -> pd.DataFrame:
    return df.ffill(limit=10).bfill(limit=10)


def episodios_3w_enmascaramiento(raiz: Path) -> list[dict]:
    eps = []
    archivos = [a for c in sorted(cfg.EVENTOS_GRADUALES) for a in sorted((raiz / str(c)).glob("WELL-*.parquet"))]
    for i, ruta in enumerate(archivos, 1):
        df = _leer_3w(ruta)
        et = df["class"].astype(float)
        anormal = et[et > 0]
        if anormal.empty:
            continue
        t_evento = anormal.index.min()
        prefijo_h = (t_evento - df.index.min()).total_seconds() / 3600
        trans_h = (et >= cfg.OFFSET_TRANSITORIO).sum() / 3600  # 1 Hz
        if prefijo_h < MIN_PREFIJO_H or trans_h < MIN_TRANSITORIO_H:
            continue
        vars_ = _variables_proceso(df)
        m = df[vars_].resample(PASO_3W).mean()
        inicio = int(np.searchsorted(m.index, t_evento))
        fin_entreno = int(FRAC_ENTRENO * inicio)
        utiles = _utiles(m.iloc[:fin_entreno])
        if len(utiles) < MIN_VARIABLES:
            continue
        m = _limpiar(m[utiles])
        if m.isna().any().any():
            m = m.dropna()
            inicio = int(np.searchsorted(m.index, t_evento))
            fin_entreno = int(FRAC_ENTRENO * inicio)
        pozo = ruta.stem.split("_")[0]
        clase_evento = int(ruta.parent.name)
        eps.append(dict(X=m.to_numpy(np.float32), columnas=utiles, fin_entreno=fin_entreno, inicio=inicio,
                        clase="falla", subtipo="gradual", fuente="3W", particion="test", pliegue=_pliegue_pozo(pozo),
                        pozo=pozo, evento=cfg.EVENTOS_3W[clase_evento], clase_3w=clase_evento,
                        id=f"3W_{ruta.stem}_c{clase_evento}"))
        if i % 20 == 0:
            print(f"    fallas graduales 3W: {i}/{len(archivos)} archivos revisados")
    return eps


def _cadenas_normales(raiz: Path) -> dict[str, list[list[Path]]]:
    """Agrupa las instancias normales de cada pozo en cadenas continuas en el tiempo."""
    por_pozo: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, Path]]] = {}
    for ruta in sorted((raiz / "0").glob("WELL-*.parquet")):
        idx = pd.read_parquet(ruta, columns=["class"]).index
        idx = pd.to_datetime(idx)
        por_pozo.setdefault(ruta.stem.split("_")[0], []).append((idx.min(), idx.max(), ruta))
    cadenas = {}
    for pozo, lista in por_pozo.items():
        lista.sort()
        grupos, actual, fin_prev = [], [], None
        for ini, fin, ruta in lista:
            if actual and (ini - fin_prev).total_seconds() / 3600 > BRECHA_CADENA_H:
                grupos.append(actual)
                actual = []
            actual.append((ini, fin, ruta))
            fin_prev = fin if fin_prev is None else max(fin_prev, fin)
        if actual:
            grupos.append(actual)
        largas = [g for g in grupos if (g[-1][1] - g[0][0]).total_seconds() / 3600 >= MIN_CADENA_H]
        if largas:
            cadenas[pozo] = largas
    return cadenas


def episodios_3w_deriva(raiz: Path) -> list[dict]:
    eps = []
    for pozo, cadenas in _cadenas_normales(raiz).items():
        ref = cadenas[0]
        fin_ref = ref[-1][1]
        posteriores = [c for c in cadenas[1:] if (c[0][0] - fin_ref).days >= MIN_SEPARACION_DIAS]
        if not posteriores:
            continue
        df_ref = pd.concat([_leer_3w(r) for _, _, r in ref])
        vars_ = _variables_proceso(df_ref)
        m_ref = df_ref[vars_].resample(PASO_3W).mean()
        for k, cad in enumerate(posteriores, 1):
            df_ev = pd.concat([_leer_3w(r) for _, _, r in cad])
            m_ev = df_ev[vars_].resample(PASO_3W).mean()
            m_ev = m_ev[m_ev.index <= m_ev.index.min() + pd.Timedelta(hours=MAX_EVAL_H)]
            # El modelo se entrena con TODO el tramo de referencia: la operación normal
            # del 3W varía dentro de un mismo día, y un 70/30 dentro del tramo ya
            # produce alarmas antes del cambio (verificado: 62 % de excesos).
            utiles = [c for c in _utiles(m_ref) if m_ev[c].notna().mean() >= FRAC_UTIL]
            if len(utiles) < MIN_VARIABLES:
                continue
            a, b = _limpiar(m_ref[utiles]).dropna(), _limpiar(m_ev[utiles]).dropna()
            dias = (b.index.min() - a.index.max()).days
            eps.append(dict(X=np.vstack([a.to_numpy(np.float32), b.to_numpy(np.float32)]), columnas=utiles,
                            fin_entreno=len(a), inicio=len(a), clase="deriva",
                            subtipo="gradual", fuente="3W", particion="test", pliegue=_pliegue_pozo(pozo), pozo=pozo,
                            separacion_dias=dias, discontinuo=True, id=f"3W_{pozo}_deriva{k:02d}"))
    return eps


# ==============================================================================
def resumen(eps: list[dict]) -> pd.DataFrame:
    filas = []
    for e in eps:
        f = {k: v for k, v in e.items() if k not in ("X", "columnas")}
        f.update(T=e["X"].shape[0], p=e["X"].shape[1])
        filas.append(f)
    return pd.DataFrame(filas)


def main() -> None:
    import joblib

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solo", choices=["tep", "3w"], default=None)
    args = p.parse_args()
    DIR_EPISODIOS.mkdir(parents=True, exist_ok=True)
    tablas = []

    if args.solo in (None, "tep"):
        t0 = time.time()
        print("TEP: construyendo episodios...")
        eps = episodios_tep()
        joblib.dump(eps, DIR_EPISODIOS / "episodios_tep.joblib", compress=3)
        tablas.append(resumen(eps))
        print(f"  {len(eps)} episodios ({time.time() - t0:.0f} s)")

    if args.solo in (None, "3w"):
        t0 = time.time()
        raiz = cfg.DIR_3W_RAW
        if not raiz.exists():
            sys.exit(f"No encuentro {raiz}.")
        print("3W: fallas graduales (brazo de enmascaramiento)...")
        eps3 = episodios_3w_enmascaramiento(raiz)
        print(f"  {len(eps3)} episodios de falla")
        print("3W: tramos normales separados en el tiempo (brazo de deriva legítima)...")
        eps_d = episodios_3w_deriva(raiz)
        print(f"  {len(eps_d)} episodios de deriva")
        eps3 += eps_d
        joblib.dump(eps3, DIR_EPISODIOS / "episodios_3w.joblib", compress=3)
        tablas.append(resumen(eps3))
        print(f"  ({time.time() - t0:.0f} s)")

    tabla = pd.concat(tablas, ignore_index=True)
    destino = DIR_EPISODIOS / "episodios_resumen.csv"
    if args.solo and destino.exists():  # conservar la otra fuente si se corrió por separado
        previa = pd.read_csv(destino)
        previa = previa[previa["fuente"] != ("TEP" if args.solo == "tep" else "3W")]
        tabla = pd.concat([previa, tabla], ignore_index=True)
    tabla.to_csv(destino, index=False)

    print("\nResumen (episodios por fuente, clase, subtipo y partición):")
    print(tabla.groupby(["fuente", "clase", "subtipo", "particion"]).size().to_string())
    print(f"\nListo. Archivos en {DIR_EPISODIOS}")


if __name__ == "__main__":
    main()
