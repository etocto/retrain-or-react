"""Descarga el 3W Dataset 2.0.0 (Petrobras) desde GitHub.

Por defecto descarga solo las instancias REALES (archivos WELL-*.parquet),
que son las que interesan para validar el caso industrial:
~1.119 archivos de 40 pozos, ~0,5 GB.

Uso:
    python 02_scripts/00_descargar_3w.py                  # solo reales
    python 02_scripts/00_descargar_3w.py --incluir-simulados   # + ~1,3 GB
    python 02_scripts/00_descargar_3w.py --max-archivos 5      # prueba rápida

La descarga es reanudable: si se corta, vuelve a ejecutar el mismo
comando y solo bajará lo que falte (compara tamaños con GitHub).

Si GitHub limita las consultas a la API (error 403), define un token:
    export GITHUB_TOKEN=ghp_xxx   (macOS/Linux)
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402


def _contexto_ssl() -> ssl.SSLContext:
    """Usa los certificados de `certifi`. El Python instalado desde python.org
    en macOS no trae certificados raíz y falla con CERTIFICATE_VERIFY_FAILED."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL = _contexto_ssl()


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "retrain-or-react"})
    token = os.environ.get("GITHUB_TOKEN")
    if token and "api.github.com" in url:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout, context=_SSL) as r:
        return r.read()


def listar_archivos(incluir_simulados: bool) -> list[dict]:
    arbol = json.loads(_get(cfg.URL_ARBOL_3W))
    if arbol.get("truncated"):
        print("AVISO: GitHub devolvió el árbol truncado; puede faltar algún archivo.")
    archivos = []
    for nodo in arbol["tree"]:
        ruta = nodo["path"]
        if not (ruta.startswith("dataset/") and ruta.endswith(".parquet")):
            continue
        nombre = ruta.rsplit("/", 1)[-1]
        es_real = nombre.startswith("WELL-")
        if es_real or incluir_simulados:
            archivos.append({"ruta": ruta, "tamano": nodo["size"]})
    # también el archivo de configuración del dataset
    archivos.append({"ruta": "dataset/dataset.ini", "tamano": None})
    return archivos


def descargar(archivos: list[dict], destino: Path, reintentos: int = 3) -> None:
    total = len(archivos)
    bajados = omitidos = fallidos = 0
    for i, a in enumerate(archivos, 1):
        rel = Path(a["ruta"]).relative_to("dataset")
        salida = destino / rel
        if salida.exists() and (a["tamano"] is None or salida.stat().st_size == a["tamano"]):
            omitidos += 1
            continue
        salida.parent.mkdir(parents=True, exist_ok=True)
        url = f"{cfg.URL_RAW_3W}/{a['ruta']}"
        for intento in range(1, reintentos + 1):
            try:
                datos = _get(url)
                tmp = salida.with_suffix(salida.suffix + ".part")
                tmp.write_bytes(datos)
                tmp.replace(salida)
                bajados += 1
                break
            except Exception as e:  # noqa: BLE001
                if intento == reintentos:
                    print(f"  FALLÓ {a['ruta']}: {e}")
                    fallidos += 1
                else:
                    time.sleep(2 * intento)
        if i % 25 == 0 or i == total:
            print(f"  {i}/{total}  (nuevos {bajados}, ya estaban {omitidos}, fallidos {fallidos})")
    print(f"\nListo: {bajados} descargados, {omitidos} ya existían, {fallidos} fallidos.")
    if fallidos:
        print("Vuelve a ejecutar el script para reintentar los que fallaron.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--incluir-simulados", action="store_true",
                   help="Descargar también las instancias SIMULATED y DRAWN (~1,35 GB extra).")
    p.add_argument("--max-archivos", type=int, default=None,
                   help="Descargar solo N archivos (para probar).")
    p.add_argument("--destino", type=Path, default=cfg.DIR_3W_RAW,
                   help=f"Carpeta de destino (por defecto {cfg.DIR_3W_RAW}).")
    args = p.parse_args()

    print("Consultando la lista de archivos del 3W en GitHub...")
    archivos = listar_archivos(args.incluir_simulados)
    if args.max_archivos:
        archivos = archivos[: args.max_archivos] + [archivos[-1]]
    gb = sum(a["tamano"] or 0 for a in archivos) / 1e9
    print(f"{len(archivos)} archivos (~{gb:.2f} GB) -> {args.destino}\n")
    descargar(archivos, args.destino)


if __name__ == "__main__":
    main()
