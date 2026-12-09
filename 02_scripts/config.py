"""Configuración central del proyecto "Retrain or react?".

Todas las rutas se resuelven respecto a la raíz del proyecto (la carpeta
que contiene 02_scripts/), así que los scripts funcionan sin importar
desde dónde se ejecuten.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

DIR_LITERATURA = RAIZ / "00_literatura"
# Los datos pesados pueden vivir FUERA de Google Drive (evita sincronizar
# ~0,5 GB y más de mil archivos). Para eso define la variable de entorno:
#   export RRR_DATOS=~/dataset/retrain_or_react
DIR_DATOS = Path(os.environ["RRR_DATOS"]).expanduser() if os.environ.get("RRR_DATOS") else RAIZ / "01_datos"
DIR_3W_RAW = DIR_DATOS / "raw" / "3w"
DIR_PROCESADOS = DIR_DATOS / "processed"
DIR_RESULTADOS = RAIZ / "03_resultados"
DIR_EXPLORACION_3W = DIR_RESULTADOS / "00_exploracion_3w"

# --- 3W Dataset (Petrobras) -------------------------------------------------
# Repositorio oficial: https://github.com/petrobras/3W  (licencia CC BY 4.0)
REPO_3W = "petrobras/3W"
RAMA_3W = "main"
URL_ARBOL_3W = f"https://api.github.com/repos/{REPO_3W}/git/trees/{RAMA_3W}?recursive=1"
URL_RAW_3W = f"https://raw.githubusercontent.com/{REPO_3W}/{RAMA_3W}"

# Etiquetas definidas en dataset/dataset.ini (versión 2.0.0 del dataset)
EVENTOS_3W = {
    0: "Normal",
    1: "Abrupt Increase of BSW",
    2: "Spurious Closure of DHSV",
    3: "Severe Slugging",
    4: "Flow Instability",
    5: "Rapid Productivity Loss",
    6: "Quick Restriction in PCK",
    7: "Scaling in PCK",
    8: "Hydrate in Production Line",
    9: "Hydrate in Service Line",
}
OFFSET_TRANSITORIO = 100  # etiqueta 10X = fase transitoria del evento X

# Eventos de desarrollo gradual: los más relevantes para estudiar el
# enmascaramiento (una falla lenta que un modelo adaptativo puede absorber).
EVENTOS_GRADUALES = {5, 7, 8, 9}

# --- TEP extendido (Reinartz, Kulahci & Ravn, 2021) ---------------------------
# DTU Data / figshare, artículo 13385936, licencia CC0. Un archivo HDF5 por
# modo de operación (~24 GB cada uno). 28 fallas x 500 corridas por modo,
# más cambios de set-point y transiciones entre modos. 100 h por corrida,
# muestreo cada 3 min (2000 muestras); la falla se introduce en la muestra 600.
# El HDF5 crudo (~24 GB) puede guardarse FUERA de Google Drive para no
# sincronizarlo:  export RRR_TEP_RAW=~/dataset/tep_raw
# Los .npz extraídos sí quedan en el proyecto (01_datos/processed/tep).
DIR_TEP_RAW = (Path(os.environ["RRR_TEP_RAW"]).expanduser() if os.environ.get("RRR_TEP_RAW")
               else DIR_DATOS / "raw" / "tep")
DIR_TEP_PROC = DIR_PROCESADOS / "tep"
ID_ARCHIVO_TEP = {1: 26003087, 2: 26003162, 3: 26003492, 4: 26024015, 5: 26028068, 6: 26034659}
URLS_TEP = {m: f"https://data.dtu.dk/ndownloader/files/{fid}" for m, fid in ID_ARCHIVO_TEP.items()}


def enlaces_tep(modo: int) -> list[str]:
    """Enlaces alternativos al mismo archivo (DTU Data se sirve sobre figshare)."""
    fid = ID_ARCHIVO_TEP[modo]
    return [f"https://data.dtu.dk/ndownloader/files/{fid}",
            f"https://ndownloader.figshare.com/files/{fid}",
            f"https://figshare.com/ndownloader/files/{fid}"]
TAMANO_TEP_BYTES = {1: 23_924_710_848, 2: 23_897_125_720, 3: 23_921_551_744,
                    4: 23_219_369_960, 5: 23_890_304_712, 6: 23_907_566_544}
MUESTRA_INICIO_FALLA_TEP = 600
# Tipo de cada falla según Reinartz et al. (2021) / Anzai & Pinto (2026, Tabla 3)
TIPO_FALLA_TEP = {**{k: "escalon" for k in range(1, 8)},
                  **{k: "aleatoria" for k in (8, 9, 10, 11, 12, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28)},
                  13: "deriva_lenta", 14: "valvula_pegada", 15: "valvula_pegada",
                  19: "desconocida", 20: "desconocida"}

DIR_ESTRUCTURA_TEP = DIR_RESULTADOS / "01_estructura_tep"

# Verificado en los datos extraídos (23-sep-2026):
# - Columna 0 = tiempo (h); muestreo 0,05 h (3 min); 100 h por corrida.
# - idv_init / setpoint_init: fila 0 = valor inicial, fila 1 = valor nuevo,
#   fila 2 = instante del cambio en horas -> todas las fallas, cambios de
#   set-point y transiciones empiezan a las 30 h (muestra 600).
# - Columnas 23-41 son analizadores de composición con muestreo lento
#   (valores repetidos): se excluyen, como es práctica habitual con el TEP.
# - Variables usadas: XMEAS 1-22 (columnas 1-22) y XMV 1-11 (columnas 42-52);
#   se excluye el agitador (columna 53), constante.
COLUMNAS_TEP = list(range(1, 23)) + list(range(42, 53))
MUESTRA_CAMBIO_TEP = 600

# Variables continuas de proceso (se excluyen estados de válvulas y etiquetas)
PREFIJOS_ESTADO = ("ESTADO-",)
COLUMNAS_ETIQUETA = ("class", "state")
