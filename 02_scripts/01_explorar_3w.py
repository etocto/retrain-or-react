"""Exploración del 3W Dataset: ¿sirve como caso real para "Retrain or react?"?

Responde las preguntas que deciden si el 3W puede ser el caso industrial
del artículo:

  P1. ¿Cuántas instancias reales hay por pozo y por tipo de evento?
  P2. ¿Cuánto dura cada instancia y cómo se reparte entre normal,
      transitorio de falla y falla en estado estacionario?
  P3. ¿Se pueden ENCADENAR las instancias de un pozo en el tiempo
      (secuencias largas donde un modelo se actualice varias veces)?
  P4. ¿Hay cambios de estado operativo (etiqueta `state`) dentro de la
      operación normal? -> son los "cambios legítimos" frente a las fallas.
  P5. ¿Qué variables están realmente disponibles (no vacías ni congeladas)?

Uso (después de 00_descargar_3w.py):
    python 02_scripts/01_explorar_3w.py
    python 02_scripts/01_explorar_3w.py --brecha-horas 2

Salidas en 03_resultados/00_exploracion_3w/:
    inventario_instancias.csv   una fila por instancia
    resumen_pozos.csv           una fila por pozo
    cadenas_temporales.csv      secuencias encadenadas por pozo
    disponibilidad_variables.csv
    transiciones_estado.csv     conteo de estados operativos
    linea_tiempo_pozos.png      figura: inicio de cada instancia por pozo
    REPORTE.md                  resumen legible + veredicto preliminar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402

# Paleta categórica validada (slots 1-3, válidos para todos los pares en modo claro)
COLOR_NORMAL = "#2a78d6"
COLOR_TRANSITORIO = "#eb6834"
COLOR_FALLA = "#1baf7a"
TINTA_PRIMARIA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
REJILLA = "#e4e3df"


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def listar_instancias(raiz: Path, solo_reales: bool = True) -> list[Path]:
    archivos = sorted(raiz.glob("[0-9]/*.parquet"))
    if solo_reales:
        archivos = [a for a in archivos if a.name.startswith("WELL-")]
    return archivos


def columnas_proceso(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c not in cfg.COLUMNAS_ETIQUETA and not c.startswith(cfg.PREFIJOS_ESTADO)]


def describir_instancia(ruta: Path) -> tuple[dict, pd.DataFrame, pd.Series]:
    df = pd.read_parquet(ruta)
    df = df.sort_index()
    clase_carpeta = int(ruta.parent.name)
    pozo, marca = ruta.stem.split("_", 1)

    idx = pd.to_datetime(df.index)
    n = len(df)
    inicio, fin = (idx.min(), idx.max()) if n else (pd.NaT, pd.NaT)
    duracion_h = (fin - inicio).total_seconds() / 3600 if n else 0.0
    paso_s = float(np.median(np.diff(idx.values).astype("timedelta64[s]").astype(float))) if n > 1 else np.nan

    etiquetas = df["class"] if "class" in df.columns else pd.Series(dtype="Int64")
    et = etiquetas.astype("float")
    frac_normal = float((et == 0).mean()) if n else np.nan
    frac_trans = float((et >= cfg.OFFSET_TRANSITORIO).mean()) if n else np.nan
    frac_falla = float(((et > 0) & (et < cfg.OFFSET_TRANSITORIO)).mean()) if n else np.nan
    frac_sin_etiqueta = float(et.isna().mean()) if n else np.nan

    # Momento en que comienza el evento (primera observación no normal)
    anormal = et[(et > 0)]
    t_evento = pd.to_datetime(anormal.index.min()) if len(anormal) else pd.NaT
    horas_normales_previas = ((t_evento - inicio).total_seconds() / 3600
                              if pd.notna(t_evento) else duracion_h)

    # Estados operativos (etiqueta `state`)
    estados = df["state"].astype("float") if "state" in df.columns else pd.Series(dtype=float)
    est_validos = estados.dropna()
    cambios_estado = int((est_validos.diff().fillna(0) != 0).sum())
    estados_en_normal = sorted(set(estados[et == 0].dropna().astype(int)))

    # Disponibilidad de variables: no vacía y no congelada
    procesos = columnas_proceso(df)
    disp = {}
    for c in procesos:
        s = df[c]
        frac_presente = float(s.notna().mean()) if n else 0.0
        variable = s.dropna()
        congelada = bool(len(variable) > 1 and variable.std() == 0)
        disp[c] = frac_presente if not congelada else 0.0

    fila = {
        "archivo": ruta.name,
        "pozo": pozo,
        "clase": clase_carpeta,
        "evento": cfg.EVENTOS_3W.get(clase_carpeta, "?"),
        "gradual": clase_carpeta in cfg.EVENTOS_GRADUALES,
        "inicio": inicio,
        "fin": fin,
        "n_obs": n,
        "paso_mediano_s": paso_s,
        "duracion_h": round(duracion_h, 3),
        "frac_normal": frac_normal,
        "frac_transitorio": frac_trans,
        "frac_falla_estable": frac_falla,
        "frac_sin_etiqueta": frac_sin_etiqueta,
        "inicio_evento": t_evento,
        "horas_normales_previas": round(horas_normales_previas, 3),
        "horas_transitorio": round(frac_trans * duracion_h, 3) if n else 0.0,
        "n_cambios_estado": cambios_estado,
        "estados_en_normal": ",".join(map(str, estados_en_normal)),
        "n_variables_utiles": int(sum(v >= 0.9 for v in disp.values())),
    }
    return fila, pd.Series(disp, name=ruta.name), estados.value_counts(dropna=False)


# ---------------------------------------------------------------------------
# Encadenamiento temporal por pozo
# ---------------------------------------------------------------------------
def encadenar(inv: pd.DataFrame, brecha_max_h: float) -> pd.DataFrame:
    filas = []
    for pozo, g in inv.sort_values("inicio").groupby("pozo"):
        g = g.dropna(subset=["inicio", "fin"])
        cadena, previo_fin = [], None
        for _, r in g.iterrows():
            brecha = None if previo_fin is None else (r["inicio"] - previo_fin).total_seconds() / 3600
            if cadena and (brecha is None or brecha > brecha_max_h):
                filas.append(_resumir_cadena(pozo, cadena))
                cadena = []
            cadena.append(r)
            previo_fin = r["fin"] if previo_fin is None else max(previo_fin, r["fin"])
        if cadena:
            filas.append(_resumir_cadena(pozo, cadena))
    return pd.DataFrame(filas)


def _resumir_cadena(pozo: str, cadena: list[pd.Series]) -> dict:
    c = pd.DataFrame(cadena)
    clases = c["clase"].tolist()
    return {
        "pozo": pozo,
        "n_instancias": len(c),
        "inicio": c["inicio"].min(),
        "fin": c["fin"].max(),
        "span_h": round((c["fin"].max() - c["inicio"].min()).total_seconds() / 3600, 2),
        "horas_con_datos": round(c["duracion_h"].sum(), 2),
        "clases": "-".join(map(str, clases)),
        "tiene_normal": 0 in clases,
        "tiene_falla": any(k > 0 for k in clases),
        "tiene_falla_gradual": any(k in cfg.EVENTOS_GRADUALES for k in clases),
        # normal antes de una falla dentro de la misma cadena: el caso útil
        "normal_luego_falla": any(a == 0 and b > 0 for a, b in zip(clases, clases[1:])),
    }


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------
def figura_linea_tiempo(inv: pd.DataFrame, salida: Path, max_pozos: int = 40) -> None:
    """Un punto por instancia, en su fecha de inicio: muestra si las
    instancias de cada pozo están agrupadas en el tiempo (encadenables)
    o dispersas a lo largo de años."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pozos = (inv.groupby("pozo")["archivo"].size().sort_values(ascending=False)
             .head(max_pozos).index.tolist())
    y_de = {p: i for i, p in enumerate(pozos)}
    d = inv[inv["pozo"].isin(pozos)].dropna(subset=["inicio"]).copy()
    d["y"] = d["pozo"].map(y_de)
    grupos = [
        ("Normal (clase 0)", d["clase"] == 0, COLOR_NORMAL),
        ("Falla gradual (5, 7, 8, 9)", d["gradual"], COLOR_TRANSITORIO),
        ("Otra falla (1, 2, 3, 4, 6)", (d["clase"] > 0) & ~d["gradual"], COLOR_FALLA),
    ]
    alto = max(3.0, 0.24 * len(pozos) + 1.4)
    fig, ax = plt.subplots(figsize=(11, alto), dpi=150)
    for _, mascara, color in grupos:
        sub = d[mascara]
        ax.scatter(sub["inicio"], sub["y"], s=36, color=color, edgecolors="white",
                   linewidths=1.0, zorder=3)
    ax.set_yticks(range(len(pozos)))
    ax.set_yticklabels(pozos, fontsize=7, color=TINTA_SECUNDARIA)
    ax.set_ylim(len(pozos) - 0.5, -0.5)
    ax.tick_params(axis="x", labelsize=8, colors=TINTA_SECUNDARIA)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="both", color=REJILLA, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.set_title("3W – fecha de inicio de cada instancia real, por pozo "
                 "(pozos ordenados por número de instancias)",
                 loc="left", fontsize=10, color=TINTA_PRIMARIA)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=c,
                              markeredgecolor="white", label=n) for n, _, c in grupos],
              loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=8,
              labelcolor=TINTA_PRIMARIA)
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def escribir_reporte(inv, pozos, cadenas, disp, estados, salida: Path, brecha_h: float) -> None:
    n_pozos = inv["pozo"].nunique()
    utiles = cadenas[cadenas["normal_luego_falla"]]
    utiles_grad = utiles[utiles["tiene_falla_gradual"]]
    normal_con_estados = inv[(inv["clase"] == 0) & (inv["n_cambios_estado"] > 0)]
    var_utiles = disp.mean().sort_values(ascending=False)

    # Criterios de decisión (umbrales explícitos; ajústalos si lo ves necesario)
    # Diseño "por instancia": se entrena con el tramo normal inicial y el
    # evento se desarrolla después dentro de la misma instancia.
    fallas = inv[inv["clase"] > 0]
    con_prefijo = fallas[fallas["horas_normales_previas"] >= 2]
    graduales_ok = con_prefijo[con_prefijo["gradual"] & (con_prefijo["horas_transitorio"] >= 1)]
    # La disponibilidad de variables cambia por pozo: se evalúa por instancia
    graduales_listas = graduales_ok[graduales_ok["n_variables_utiles"] >= 6]
    n_largas = int((cadenas["span_h"] >= 24).sum())
    n_var = int((var_utiles >= 0.9).sum())
    # Brazo de "deriva legítima": pozos con >= 2 tramos normales largos
    # separados por >= 30 días (el proceso cambia sin que haya falla)
    normales_largas = cadenas[(cadenas["clases"].str.fullmatch(r"0(-0)*")) & (cadenas["span_h"] >= 24)]
    pozos_deriva = []
    for pozo, g in normales_largas.groupby("pozo"):
        if len(g) >= 2 and (g["inicio"].max() - g["inicio"].min()).days >= 30:
            pozos_deriva.append(pozo)
    c1 = len(con_prefijo) >= 20
    c2 = len(graduales_ok) >= 10
    c3 = n_largas >= 10
    c4 = len(graduales_listas) >= 10
    c5 = len(pozos_deriva) >= 3

    lineas = [
        "# Exploración del 3W Dataset (instancias reales)",
        "",
        f"- Instancias reales analizadas: **{len(inv)}** de **{n_pozos}** pozos",
        f"- Horas totales con datos: **{inv['duracion_h'].sum():,.0f} h**",
        f"- Duración por instancia (mediana / p90): **{inv['duracion_h'].median():.1f} h / {inv['duracion_h'].quantile(.9):.1f} h**",
        f"- Paso de muestreo mediano: **{inv['paso_mediano_s'].median():.0f} s**",
        "",
        "## P1. Instancias por tipo de evento",
        "",
        inv.groupby(["clase", "evento"]).agg(instancias=("archivo", "size"), pozos=("pozo", "nunique"),
                                             horas=("duracion_h", "sum")).round(1).to_markdown(),
        "",
        "## P2. Composición de etiquetas en instancias con falla",
        "",
        inv[inv["clase"] > 0].groupby("evento")[["frac_normal", "frac_transitorio", "frac_falla_estable",
                                                 "horas_normales_previas"]].median().round(3).to_markdown(),
        "",
        f"## P3. Encadenamiento temporal (brecha máxima entre instancias: {brecha_h} h)",
        "",
        f"- Cadenas formadas: **{len(cadenas)}**",
        f"- Cadenas con ≥ 24 h de extensión: **{(cadenas['span_h'] >= 24).sum()}**",
        f"- Cadenas con normal seguida de falla: **{len(utiles)}** (con falla gradual: **{len(utiles_grad)}**)",
        "",
        "Las 10 cadenas más largas:",
        "",
        cadenas.sort_values("span_h", ascending=False).head(10)[
            ["pozo", "n_instancias", "span_h", "horas_con_datos", "clases"]].to_markdown(index=False),
        "",
        "## P4. Estados operativos",
        "",
        f"- Instancias normales con al menos un cambio de `state`: **{len(normal_con_estados)}**",
        "- Frecuencia global de cada código de `state` (consultar su significado en el artículo de",
        "  Scientific Data 2026 del 3W antes de interpretarlos):",
        "",
        estados.rename("observaciones").to_frame().to_markdown(),
        "",
        "## P5. Variables disponibles (fracción media de datos útiles por instancia)",
        "",
        var_utiles.round(3).rename("disponibilidad").to_frame().to_markdown(),
        "",
        "## Veredicto preliminar (criterios con umbrales explícitos)",
        "",
        f"| Criterio | Umbral | Cumple |",
        f"|---|---|---|",
        f"| C1. Instancias con falla y ≥ 2 h de operación normal previa | ≥ 20 | {'Sí' if c1 else 'No'} ({len(con_prefijo)}) |",
        f"| C2. De ellas, fallas graduales con ≥ 1 h de transitorio | ≥ 10 | {'Sí' if c2 else 'No'} ({len(graduales_ok)}) |",
        f"| C3. Secuencias de ≥ 24 h (varias actualizaciones del modelo) | ≥ 10 | {'Sí' if c3 else 'No'} ({n_largas}) |",
        f"| C4. Fallas graduales de C2 con ≥ 6 variables útiles (≥ 90 %) | ≥ 10 | {'Sí' if c4 else 'No'} ({len(graduales_listas)}) |",
        f"| C5. Pozos con ≥ 2 tramos normales de ≥ 24 h separados ≥ 30 días (deriva legítima) | ≥ 3 | {'Sí' if c5 else 'No'} ({len(pozos_deriva)}: {', '.join(pozos_deriva)}) |",
        "",
        f"Referencia: variables con ≥ 90 % de datos útiles en promedio global: {n_var}. "
        f"Instancias normales con cambios de `state`: {len(normal_con_estados)}.",
        "",
        f"Cadenas en que una instancia normal precede a una de falla (mismo pozo): {len(utiles)} "
        f"(con falla gradual: {len(utiles_grad)}).",
        "",
    ]
    if all([c1, c2, c4, c5]):
        lineas.append("**3W sirve como caso real con dos brazos**: (a) enmascaramiento, entrenando con el tramo "
                      "normal inicial de cada falla gradual y actualizando el modelo mientras la falla se "
                      "desarrolla; (b) deriva legítima, aplicando a tramos normales posteriores del mismo pozo "
                      "un modelo entrenado meses antes.")
    elif c1 and c2 and c4:
        lineas.append("**3W sirve para el brazo de enmascaramiento** (fallas graduales por instancia); "
                      "la deriva legítima debe estudiarse en TEP/PRONTO.")
    else:
        lineas.append("**3W no alcanza como caso real principal** con estos umbrales; revisar los criterios "
                      "que fallan y considerar PRONTO.")
    salida.write_text("\n".join(lineas), encoding="utf-8")


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--origen", type=Path, default=cfg.DIR_3W_RAW, help="Carpeta con las subcarpetas 0..9 del 3W.")
    p.add_argument("--salida", type=Path, default=cfg.DIR_EXPLORACION_3W)
    p.add_argument("--brecha-horas", type=float, default=1.0,
                   help="Brecha máxima (h) para considerar dos instancias contiguas en la misma cadena.")
    args = p.parse_args()

    archivos = listar_instancias(args.origen)
    if not archivos:
        sys.exit(f"No encontré instancias WELL-*.parquet en {args.origen}. Corre primero 00_descargar_3w.py")
    args.salida.mkdir(parents=True, exist_ok=True)
    print(f"Analizando {len(archivos)} instancias reales...")

    filas, disps, estados = [], [], []
    for i, a in enumerate(archivos, 1):
        try:
            f, d, e = describir_instancia(a)
            filas.append(f); disps.append(d); estados.append(e)
        except Exception as ex:  # noqa: BLE001
            print(f"  No pude leer {a.name}: {ex}")
        if i % 100 == 0:
            print(f"  {i}/{len(archivos)}")

    inv = pd.DataFrame(filas).sort_values(["pozo", "inicio"])
    disp = pd.DataFrame(disps).fillna(0.0)
    est = pd.concat(estados, axis=1).sum(axis=1).sort_index() if estados else pd.Series(dtype=float)
    est.index = [("NaN" if pd.isna(k) else int(k)) for k in est.index]

    pozos = inv.groupby("pozo").agg(
        instancias=("archivo", "size"),
        normales=("clase", lambda s: int((s == 0).sum())),
        con_falla=("clase", lambda s: int((s > 0).sum())),
        eventos=("clase", lambda s: ",".join(map(str, sorted(set(s))))),
        horas=("duracion_h", "sum"),
        primera=("inicio", "min"),
        ultima=("fin", "max"),
    )
    pozos["horas"] = pozos["horas"].round(2)
    cadenas = encadenar(inv, args.brecha_horas)

    inv.to_csv(args.salida / "inventario_instancias.csv", index=False)
    pozos.to_csv(args.salida / "resumen_pozos.csv")
    cadenas.to_csv(args.salida / "cadenas_temporales.csv", index=False)
    disp.mean().sort_values(ascending=False).rename("disponibilidad_media").to_csv(
        args.salida / "disponibilidad_variables.csv")
    est.rename("observaciones").to_csv(args.salida / "transiciones_estado.csv")
    figura_linea_tiempo(inv, args.salida / "linea_tiempo_pozos.png")
    escribir_reporte(inv, pozos, cadenas, disp, est, args.salida / "REPORTE.md", args.brecha_horas)
    print(f"\nListo. Revisa {args.salida / 'REPORTE.md'}")


if __name__ == "__main__":
    main()
