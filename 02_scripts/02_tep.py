"""Tennessee Eastman extendido (Reinartz et al., 2021): explorar, descargar y extraer.

El conjunto completo pesa ~142 GB (6 archivos HDF5 de ~24 GB, uno por modo).
Para este artículo basta el MODO 1: contiene la operación base, las fallas
y, según los autores, las transiciones hacia los otros modos (Anzai & Pinto,
2026, usaron justamente las transiciones Modo 1 -> 2..6).

Tres pasos, en este orden:

  1) explorar   Lee SOLO la estructura interna del archivo (grupos, tamaños)
                sin descargarlo, leyéndolo por partes desde el servidor.
                Guarda el resultado en 03_resultados/01_estructura_tep/.
                    python 02_scripts/02_tep.py explorar --modo 1

  2) descargar  Descarga el archivo completo del modo (~24 GB, reanudable).
                Solo si la lectura remota del paso 3 resulta lenta.
                    python 02_scripts/02_tep.py descargar --modo 1

  3) extraer    Extrae un subconjunto (fallas y corridas elegidas) a archivos
                .npz pequeños en 01_datos/processed/tep/. Funciona leyendo en
                remoto (por defecto) o desde el archivo descargado (--local).
                    python 02_scripts/02_tep.py extraer --modo 1
                Por defecto extrae el diseño completo del artículo: fallas
                1, 2, 4, 5, 7 (escalón), 13 (deriva lenta) y 14 (válvula) en
                sus 4 intensidades x 30 corridas; los 12 set-points con sus
                rampas y magnitudes; y las transiciones Modo 1 -> 2..6.
                Es reanudable: si se corta, vuelve a ejecutarlo.

Requisitos adicionales: h5py, requests, certifi (ver requirements.txt).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402


# ---------------------------------------------------------------------------
# Apertura del archivo (remoto por rangos HTTP o local)
# ---------------------------------------------------------------------------
def abrir_h5(modo: int, local: bool, ruta_local: Path | None = None):
    import h5py

    if local:
        ruta = ruta_local or (cfg.DIR_TEP_RAW / f"TEP_Mode{modo}.h5")
        if not ruta.exists():
            sys.exit(f"No encuentro {ruta}. Descárgalo con: python 02_scripts/02_tep.py descargar --modo {modo}")
        return h5py.File(ruta, "r"), None

    # Se prueban los enlaces conocidos del mismo archivo (DTU y figshare) y se
    # usa el primero que devuelva realmente un archivo HDF5.
    informes = []
    for url in cfg.enlaces_tep(modo):
        try:
            fh = ArchivoRemoto(url, cfg.TAMANO_TEP_BYTES[modo], bloque=128 * 2**10, max_bloques=4096)
            ok, informe = fh.diagnosticar()
        except Exception as e:  # noqa: BLE001
            ok, informe = False, f"{url}\n    error: {e}"
        informes.append(informe)
        if ok:
            print(f"Usando {url}")
            return h5py.File(fh, "r"), fh
    sys.exit("Ningún enlace devolvió el archivo HDF5 esperado:\n  " + "\n  ".join(informes) +
             "\nCopia este mensaje y compártelo. Alternativa: descarga completa con\n"
             f"    python 02_scripts/02_tep.py descargar --modo {modo}")


FIRMA_HDF5 = b"\x89HDF\r\n\x1a\n"


class ArchivoRemoto(io.RawIOBase):
    """Archivo de solo lectura servido por HTTP, leído por rangos de bytes.

    Solo descarga los bloques que h5py pide, y los guarda en una caché en
    memoria. Usa `requests` con los certificados de `certifi` y vuelve a
    resolver la redirección si el enlace temporal del almacenamiento caduca.
    """

    def __init__(self, url: str, tamano: int, bloque: int = 4 * 2**20, max_bloques: int = 256):
        import certifi
        import requests

        self.url_origen, self.tamano, self.bloque = url, tamano, bloque
        self.max_bloques = max_bloques
        self.sesion = requests.Session()
        self.sesion.verify = certifi.where()
        self.sesion.headers["User-Agent"] = "retrain-or-react/1.0"
        self.sesion.trust_env = True
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self.orden: list[int] = []
        self.pedidos = 0
        self.url = self._resolver()

    # -- red ------------------------------------------------------------------
    def _resolver(self) -> str:
        r = self.sesion.get(self.url_origen, headers={"Range": "bytes=0-0"}, stream=True,
                            allow_redirects=True, timeout=60)
        r.close()
        return r.url

    def _pedir(self, ini: int, fin: int) -> bytes:
        for intento in range(4):
            r = self.sesion.get(self.url, headers={"Range": f"bytes={ini}-{fin}"}, timeout=120)
            if r.status_code == 206:
                self.pedidos += 1
                return r.content
            if r.status_code in (401, 403, 410) and intento < 3:
                self.url = self._resolver()  # enlace temporal caducado
                continue
            if r.status_code == 200:
                raise IOError("El servidor ignoró la petición por rangos (respondió 200 con el archivo "
                              "completo). Usa la descarga completa: python 02_scripts/02_tep.py descargar")
            if r.status_code >= 500 and intento < 3:
                time.sleep(2 * (intento + 1))
                continue
            raise IOError(f"HTTP {r.status_code} al pedir bytes {ini}-{fin}: {r.text[:300]!r}")
        raise IOError("No se pudo leer el rango después de varios intentos.")

    def diagnosticar(self) -> tuple[bool, str]:
        """Pide los primeros 512 bytes y comprueba la firma HDF5."""
        r = self.sesion.get(self.url, headers={"Range": "bytes=0-511"}, timeout=60)
        ok = r.status_code == 206 and r.content.startswith(FIRMA_HDF5)
        informe = (f"{self.url_origen}\n    HTTP {r.status_code} | tipo {r.headers.get('Content-Type')} | "
                   f"{len(r.content)} bytes | URL final {self.url[:80]}\n"
                   f"    primeros bytes: {r.content[:48]!r}")
        return ok, informe

    def leer_rangos(self, rangos: list[tuple[int, int]], hilos: int = 8) -> list[bytes]:
        """Descarga en paralelo rangos exactos (inicio, n_bytes). Cada hilo usa su
        propia sesión; si el enlace temporal caduca, se renueva una sola vez."""
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import certifi
        import requests

        local = threading.local()
        candado = threading.Lock()

        def sesion():
            if not hasattr(local, "s"):
                local.s = requests.Session()
                local.s.verify = certifi.where()
                local.s.headers["User-Agent"] = "retrain-or-react/1.0"
            return local.s

        def una(rango):
            ini, n = rango
            for intento in range(5):
                url = self.url
                try:
                    r = sesion().get(url, headers={"Range": f"bytes={ini}-{ini + n - 1}"}, timeout=300)
                except Exception:  # noqa: BLE001
                    time.sleep(2 * (intento + 1))
                    continue
                if r.status_code == 206 and len(r.content) == n:
                    return r.content
                if r.status_code in (401, 403, 410):
                    with candado:
                        if self.url == url:
                            self.url = self._resolver()
                    continue
                time.sleep(2 * (intento + 1))
            raise IOError(f"No se pudo descargar el rango {ini}+{n} tras varios intentos.")

        with ThreadPoolExecutor(max_workers=hilos) as ex:
            return list(ex.map(una, rangos))

    # -- interfaz de archivo ---------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, desplazamiento: int, desde: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.tamano}[desde]
        self.pos = max(0, base + desplazamiento)
        return self.pos

    def _bloque(self, k: int) -> bytes:
        if k in self.cache:
            return self.cache[k]
        ini = k * self.bloque
        fin = min(ini + self.bloque, self.tamano) - 1
        datos = self._pedir(ini, fin)
        self.cache[k] = datos
        self.orden.append(k)
        if len(self.orden) > self.max_bloques:
            self.cache.pop(self.orden.pop(0), None)
        return datos

    def readinto(self, b) -> int:
        n = min(len(b), self.tamano - self.pos)
        if n <= 0:
            return 0
        vista, escrito = memoryview(b), 0
        while escrito < n:
            k, off = divmod(self.pos + escrito, self.bloque)
            trozo = self._bloque(k)[off: off + (n - escrito)]
            vista[escrito: escrito + len(trozo)] = trozo
            escrito += len(trozo)
        self.pos += n
        return n

    def read(self, n: int = -1) -> bytes:
        n = self.tamano - self.pos if n is None or n < 0 else n
        buf = bytearray(n)
        leidos = self.readinto(buf)
        return bytes(buf[:leidos])


# ---------------------------------------------------------------------------
# 1) Explorar la estructura
# ---------------------------------------------------------------------------
_PATRON_NUM = re.compile(r"\d+")


def _patron(nombre: str) -> str:
    return _PATRON_NUM.sub("#", nombre)


def recorrer(grupo, profundidad_max: int, max_hijos: int = 6) -> dict:
    """Describe el árbol HDF5 agrupando hijos con el mismo patrón de nombre
    (p. ej. Run1..Run500 -> 'Run#' x500) para no recorrer miles de nodos."""
    import h5py

    nodo: dict = {"atributos": {k: str(v)[:200] for k, v in grupo.attrs.items()}}
    if isinstance(grupo, h5py.Dataset):
        nodo.update(tipo="dataset", forma=list(grupo.shape), dtype=str(grupo.dtype),
                    chunks=list(grupo.chunks) if grupo.chunks else None)
        return nodo
    nodo["tipo"] = "grupo"
    if profundidad_max <= 0:
        nodo["hijos"] = f"{len(grupo)} (no explorados)"
        return nodo
    patrones: dict[str, list[str]] = {}
    for nombre in grupo.keys():
        patrones.setdefault(_patron(nombre), []).append(nombre)
    hijos = {}
    for pat, nombres in patrones.items():
        nombres = sorted(nombres, key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)])
        if len(nombres) > max_hijos:
            muestra = nombres[0]
            hijos[f"{pat}  [x{len(nombres)}: {nombres[0]} .. {nombres[-1]}]"] = recorrer(
                grupo[muestra], profundidad_max - 1, max_hijos)
        else:
            for n in nombres:
                hijos[n] = recorrer(grupo[n], profundidad_max - 1, max_hijos)
    nodo["hijos"] = hijos
    return nodo


def _imprimir(nodo: dict, nombre: str = "/", nivel: int = 0, salida: list[str] | None = None) -> list[str]:
    salida = [] if salida is None else salida
    pre = "  " * nivel
    if nodo["tipo"] == "dataset":
        salida.append(f"{pre}{nombre}  <dataset {nodo['forma']} {nodo['dtype']}>")
    else:
        salida.append(f"{pre}{nombre}/")
        if isinstance(nodo["hijos"], str):
            salida.append(f"{pre}  ... {nodo['hijos']}")
        else:
            for k, v in nodo["hijos"].items():
                _imprimir(v, k, nivel + 1, salida)
    return salida


def cmd_explorar(args) -> None:
    t0 = time.time()
    f, fh = abrir_h5(args.modo, args.local)
    print(f"Archivo abierto ({'local' if args.local else 'remoto'}) en {time.time() - t0:.1f} s. Explorando...")
    arbol = recorrer(f, args.profundidad)
    lineas = _imprimir(arbol)
    cfg.DIR_ESTRUCTURA_TEP.mkdir(parents=True, exist_ok=True)
    (cfg.DIR_ESTRUCTURA_TEP / f"estructura_mode{args.modo}.txt").write_text("\n".join(lineas), encoding="utf-8")
    (cfg.DIR_ESTRUCTURA_TEP / f"estructura_mode{args.modo}.json").write_text(
        json.dumps(arbol, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lineas[:200]))
    if len(lineas) > 200:
        print(f"... ({len(lineas) - 200} líneas más en el archivo)")
    print(f"\nListo en {time.time() - t0:.0f} s. Estructura guardada en {cfg.DIR_ESTRUCTURA_TEP}")
    f.close()
    if fh:
        fh.close()


# ---------------------------------------------------------------------------
# 2) Descarga completa (reanudable)
# ---------------------------------------------------------------------------
def cmd_descargar(args) -> None:
    import requests
    import certifi

    url = None
    for candidato in cfg.enlaces_tep(args.modo):
        try:
            ok, informe = ArchivoRemoto(candidato, cfg.TAMANO_TEP_BYTES[args.modo]).diagnosticar()
        except Exception as e:  # noqa: BLE001
            ok, informe = False, f"{candidato}: {e}"
        print(informe)
        if ok:
            url = candidato
            break
    if url is None:
        sys.exit("Ningún enlace devolvió el archivo HDF5; comparte los mensajes de arriba.")
    destino = cfg.DIR_TEP_RAW / f"TEP_Mode{args.modo}.h5"
    parcial = destino.with_name(destino.name + ".part")  # se renombra al terminar
    destino.parent.mkdir(parents=True, exist_ok=True)
    total = cfg.TAMANO_TEP_BYTES[args.modo]
    if destino.exists() and destino.stat().st_size >= total:
        print(f"Ya está completo: {destino}")
        return
    ya = parcial.stat().st_size if parcial.exists() else 0

    import shutil
    libre = shutil.disk_usage(Path.home()).free
    if libre < (total - ya) * 1.05:
        print(f"AVISO: el disco del Mac tiene {libre / 1e9:.1f} GB libres y faltan {(total - ya) / 1e9:.1f} GB. "
              "Google Drive guarda primero el archivo en el disco local antes de subirlo; "
              "si se llena, la descarga fallará. Libera espacio o usa otra carpeta.")
        if not args.forzar:
            sys.exit("Descarga no iniciada. Agrega --forzar para intentarlo de todos modos.")

    print(f"Descargando modo {args.modo}: {total / 1e9:.1f} GB -> {destino}")
    print(f"Reanudando desde {ya / 1e9:.2f} GB" if ya else "Iniciando descarga")
    with requests.get(url, headers={"Range": f"bytes={ya}-"}, stream=True, timeout=60, verify=certifi.where()) as r:
        r.raise_for_status()
        if ya and r.status_code != 206:
            sys.exit("El servidor no aceptó reanudar la descarga. Borra el archivo .part y vuelve a intentar.")
        t0, bajado = time.time(), 0
        with open(parcial, "ab") as out:
            for trozo in r.iter_content(chunk_size=8 * 2**20):
                out.write(trozo)
                bajado += len(trozo)
                if bajado % (512 * 2**20) < 8 * 2**20:
                    vel = bajado / max(time.time() - t0, 1) / 1e6
                    resta = (total - ya - bajado) / max(vel * 1e6, 1) / 60
                    print(f"  {(ya + bajado) / 1e9:6.2f} / {total / 1e9:.1f} GB  ({vel:.1f} MB/s, ~{resta:.0f} min restantes)")
                    if vel < 2 and bajado <= 512 * 2**20 + 8 * 2**20:
                        print("  AVISO: el servidor es lento. Puedes cancelar (Ctrl+C) y usar la extracción "
                              "remota, que solo baja ~1 GB:  python 02_scripts/02_tep.py extraer --modo 1")
    if parcial.stat().st_size >= total:
        parcial.replace(destino)
        with open(destino, "rb") as fh:
            ok = fh.read(8) == FIRMA_HDF5
        print(f"Descarga terminada: {destino}" + ("" if ok else "  (AVISO: la firma HDF5 no coincide)"))
    else:
        print("Descarga incompleta: vuelve a ejecutar el mismo comando para continuar.")


# ---------------------------------------------------------------------------
# 3) Extraer subconjunto de fallas individuales
# ---------------------------------------------------------------------------
_CAMPOS = ("processdata", "time_info", "idv_init", "setpoint_init")


def _num(nombre: str) -> int:
    return int(_PATRON_NUM.findall(nombre)[-1])


_REMOTO: "ArchivoRemoto | None" = None  # se fija en cmd_extraer si se lee en remoto


def _processdata_remoto(grupos: list) -> list[np.ndarray] | None:
    """Lee 'processdata' de todas las corridas pidiendo al servidor, en paralelo,
    exactamente los bytes de cada arreglo (los datasets son contiguos y sin
    compresión). Devuelve None si algún dataset no permite esta vía."""
    meta = []
    for g in grupos:
        ds = g["processdata"]
        off = ds.id.get_offset()
        if off is None or ds.chunks is not None or ds.compression is not None:
            return None
        meta.append((off, ds.shape, ds.dtype))
    bufs = _REMOTO.leer_rangos([(off, int(np.prod(sh)) * dt.itemsize) for off, sh, dt in meta])
    arrays = [np.frombuffer(b, dtype=dt).reshape(sh) for b, (off, sh, dt) in zip(bufs, meta)]
    # verificación: las 3 primeras filas deben coincidir con la lectura de h5py
    if not np.allclose(arrays[0][:3], grupos[0]["processdata"][:3], equal_nan=True):
        raise IOError("La lectura por rangos no coincide con h5py; usa la descarga completa.")
    return arrays


def _leer_episodios(grupos: list, etiqueta: str) -> dict[str, np.ndarray]:
    """Lee una lista de grupos HDF5 (una corrida cada uno) y apila sus campos."""
    t0, reg = time.time(), {c: [] for c in _CAMPOS}
    rapido = _processdata_remoto(grupos) if _REMOTO is not None else None
    for i, g in enumerate(grupos, 1):
        for c in _CAMPOS:
            if c == "processdata" and rapido is not None:
                reg[c].append(rapido[i - 1].astype(np.float32))
            else:
                reg[c].append(np.asarray(g[c][:], dtype=np.float32))
        if i % 10 == 0 or i == len(grupos):
            print(f"    {etiqueta}: {i}/{len(grupos)} ({time.time() - t0:.0f} s)")
    largo = min(x.shape[0] for x in reg["processdata"])
    return {"X": np.stack([x[:largo] for x in reg["processdata"]]),
            "time_info": np.stack(reg["time_info"]), "idv_init": np.stack(reg["idv_init"]),
            "setpoint_init": np.stack(reg["setpoint_init"])}


def _guardar(destino: Path, datos: dict, meta: dict, sobrescribir: bool) -> None:
    np.savez_compressed(destino, **datos, **{k: np.asarray(v) for k, v in meta.items()})
    print(f"  -> {destino.name}  X{tuple(datos['X'].shape)}")


def extraer_etiquetas(f, salida: Path) -> None:
    destino = salida / "etiquetas_variables.json"
    if destino.exists():
        return
    etq = {k: [x.decode() if isinstance(x, bytes) else str(x) for x in f[k][:]]
           for k in ("Processdata_Labels", "Additional_Meas_Labels") if k in f}
    destino.write_text(json.dumps(etq, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  Etiquetas de variables -> {destino.name}")


def extraer_fallas(f, modo: int, fallas: list[int], intensidades: list[int], corridas: int,
                   salida: Path, sobrescribir: bool) -> None:
    base = f[f"Mode{modo}"]["SingleFault"]["SimulationCompleted"]
    for idv in fallas:
        if f"IDV{idv}" not in base:
            print(f"  IDV{idv}: no está entre las simulaciones completas; se omite.")
            continue
        for inten in intensidades:
            nombre = f"Mode{modo}_IDVInfo_{idv}_{inten}"
            destino = salida / f"falla_mode{modo}_idv{idv:02d}_int{inten:03d}.npz"
            if nombre not in base[f"IDV{idv}"]:
                print(f"  IDV{idv} intensidad {inten}: no disponible.")
                continue
            if destino.exists() and not sobrescribir:
                print(f"  {destino.name} ya existe; se omite.")
                continue
            g = base[f"IDV{idv}"][nombre]
            runs = sorted(g.keys(), key=_num)[:corridas]
            datos = _leer_episodios([g[r] for r in runs], f"IDV{idv} int {inten}")
            _guardar(destino, datos, dict(corridas=[_num(r) for r in runs], modo=modo, idv=idv,
                                          intensidad=inten, tipo=cfg.TIPO_FALLA_TEP.get(idv, "?"),
                                          clase="falla"), sobrescribir)


def extraer_setpoints(f, modo: int, salida: Path, sobrescribir: bool) -> None:
    base = f[f"Mode{modo}"]["SpVariation"]["SimulationCompleted"]
    for sp in sorted(base.keys(), key=_num):
        destino = salida / f"setpoint_mode{modo}_sp{_num(sp):02d}.npz"
        if destino.exists() and not sobrescribir:
            print(f"  {destino.name} ya existe; se omite.")
            continue
        grupos, rampas, magnitudes = [], [], []
        for tr in sorted(base[sp].keys(), key=_num):
            for mg in sorted(base[sp][tr].keys(), key=_num):
                grupos.append(base[sp][tr][mg])
                rampas.append(_num(tr))
                magnitudes.append(_num(mg))
        datos = _leer_episodios(grupos, sp)
        _guardar(destino, datos, dict(modo=modo, setpoint=_num(sp), t_rampa=rampas, magnitud_pct=magnitudes,
                                      clase=["normal" if m == 100 else "deriva_legitima" for m in magnitudes]),
                 sobrescribir)


def extraer_transiciones(f, modo: int, salida: Path, sobrescribir: bool) -> None:
    destino = salida / f"transicion_mode{modo}.npz"
    if destino.exists() and not sobrescribir:
        print(f"  {destino.name} ya existe; se omite.")
        return
    base = f[f"Mode{modo}"]["ModeTransition"]["SimulationCompleted"]
    grupos, destinos, tiempos = [], [], []
    for tr in sorted(base.keys(), key=_num):
        for tt in sorted(base[tr].keys(), key=_num):
            grupos.append(base[tr][tt])
            destinos.append(_num(tr))
            tiempos.append(_num(tt))
    datos = _leer_episodios(grupos, "transiciones")
    _guardar(destino, datos, dict(modo=modo, modo_destino=destinos, t_transicion=tiempos,
                                  clase="deriva_legitima"), sobrescribir)


def cmd_extraer(args) -> None:
    t0 = time.time()
    global _REMOTO
    f, fh = abrir_h5(args.modo, args.local)
    _REMOTO = fh
    salida = cfg.DIR_TEP_PROC
    salida.mkdir(parents=True, exist_ok=True)
    extraer_etiquetas(f, salida)
    if args.grupo in ("fallas", "todo"):
        print("Fallas individuales:")
        extraer_fallas(f, args.modo, args.fallas, args.intensidades, args.corridas, salida, args.sobrescribir)
    if args.grupo in ("setpoints", "todo"):
        print("Cambios de set-point (deriva legítima y corridas normales):")
        extraer_setpoints(f, args.modo, salida, args.sobrescribir)
    if args.grupo in ("transiciones", "todo"):
        print("Transiciones entre modos (deriva legítima):")
        extraer_transiciones(f, args.modo, salida, args.sobrescribir)
    f.close()
    if fh:
        fh.close()
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos en {salida}")


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("explorar", help="Leer la estructura del archivo sin descargarlo.")
    e.add_argument("--modo", type=int, default=1, choices=range(1, 7))
    e.add_argument("--profundidad", type=int, default=8)
    e.add_argument("--local", action="store_true", help="Usar el archivo descargado en 01_datos/raw/tep/.")
    e.set_defaults(func=cmd_explorar)

    d = sub.add_parser("descargar", help="Descargar el archivo completo de un modo (~24 GB).")
    d.add_argument("--modo", type=int, default=1, choices=range(1, 7))
    d.add_argument("--forzar", action="store_true", help="Descargar aunque el disco parezca no tener espacio.")
    d.set_defaults(func=cmd_descargar)

    x = sub.add_parser("extraer", help="Extraer el diseño experimental a archivos .npz.")
    x.add_argument("--modo", type=int, default=1, choices=range(1, 7))
    x.add_argument("--grupo", choices=["fallas", "setpoints", "transiciones", "todo"], default="todo")
    x.add_argument("--fallas", type=int, nargs="+", default=[1, 2, 4, 5, 7, 13, 14],
                   help="Fallas (IDV). Por defecto: escalones 1,2,4,5,7; deriva lenta 13; válvula 14.")
    x.add_argument("--intensidades", type=int, nargs="+", default=[25, 50, 75, 100])
    x.add_argument("--corridas", type=int, default=30, help="Corridas (semillas) por falla e intensidad.")
    x.add_argument("--local", action="store_true")
    x.add_argument("--sobrescribir", action="store_true")
    x.set_defaults(func=cmd_extraer)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
