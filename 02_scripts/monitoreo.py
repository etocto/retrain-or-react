"""Biblioteca común de monitoreo (la usan 04_politicas.py y 05_evaluar.py).

Contiene:
  - Modelo PCA con estadístico SPE y límite de control empírico (cuantil del SPE
    por validación cruzada por bloques; el límite de Box queda como referencia).
  - Regla de persistencia (r muestras consecutivas sobre el límite).
  - Longitud de bloque L y estadísticos de referencia de los bloques de log SPE.
  - Simulación de los modelos adaptativos de referencia:
      P1/P2  PCA recursivo con factor de olvido (Li et al., 2000)
      P3     PCA de ventana móvil con horizonte N (Wang et al., 2005)
      P4     detector ADWIN sobre el SPE (Bifet & Gavaldà, 2007; implementación BibMon)
  - Contribuciones NNV e índice de dispersión S (Anzai & Pinto, 2026; implementación BibMon).

Todas las funciones trabajan con índices de muestra enteros.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

import bibmon_nnv

CPV = 0.90            # varianza acumulada para elegir el número de componentes
ALFA = 0.01           # nivel del límite de control del SPE
PERSISTENCIA = 3      # r: muestras consecutivas sobre el límite para declarar alarma
AUTOCORR_MAX = 0.10   # L: menor bloque con autocorrelación de orden 1 de las medias < 0,1
MIN_BLOQUES_REF = 10  # L no puede dejar menos de 10 bloques en la ventana de entrenamiento
EMA_NNV = 0.05        # suavizado del valor de referencia NNV (valor por defecto de BibMon)
EPS = 1e-12


# ==============================================================================
# Modelo PCA
# ==============================================================================
class ModeloPCA:
    """PCA sobre datos estandarizados, con SPE y límite de Box (1954)."""

    def __init__(self, media: np.ndarray, cov: np.ndarray, cpv: float = CPV, alfa: float = ALFA,
                 factor: float = 1.0):
        self.media = np.asarray(media, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        desv = np.sqrt(np.clip(np.diag(self.cov), 0, None))
        desv[desv < 1e-9] = 1.0
        self.desv = desv
        R = self.cov / np.outer(desv, desv)
        w, V = np.linalg.eigh((R + R.T) / 2)
        orden = np.argsort(w)[::-1]
        w, V = np.clip(w[orden], 0, None), V[:, orden]
        m = len(w)
        a = int(np.searchsorted(np.cumsum(w) / max(w.sum(), EPS), cpv) + 1)
        self.a = max(1, min(a, m - 1))
        self.P = V[:, :self.a]
        self.limite_box = limite_box(w[self.a:], alfa)
        self.factor = factor
        self.limite = factor * self.limite_box

    @classmethod
    def ajustar(cls, X: np.ndarray, **kw) -> "ModeloPCA":
        X = np.asarray(X, dtype=float)
        return cls(X.mean(0), np.cov(X, rowvar=False), **kw)

    def estandarizar(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.media) / self.desv

    def reconstruir(self, Z: np.ndarray) -> np.ndarray:
        """Proyección en el subespacio principal (equivale a map_from_X de BibMon)."""
        return Z @ self.P @ self.P.T

    def spe(self, X: np.ndarray) -> np.ndarray:
        Z = self.estandarizar(X)
        E = Z - self.reconstruir(Z)
        return np.einsum("ij,ij->i", E, E)


def spe_validacion_cruzada(X: np.ndarray, k: int = 5) -> np.ndarray:
    """SPE fuera de muestra de la ventana de entrenamiento con k pliegues contiguos
    (bloques consecutivos, para respetar la autocorrelación)."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    cortes = np.linspace(0, n, k + 1).astype(int)
    out = np.empty(n)
    for i in range(k):
        ent = np.r_[0:cortes[i], cortes[i + 1]:n]
        out[cortes[i]:cortes[i + 1]] = ModeloPCA.ajustar(X[ent]).spe(X[cortes[i]:cortes[i + 1]])
    return out


def ajustar_calibrado(X: np.ndarray, alfa: float = ALFA) -> tuple["ModeloPCA", np.ndarray]:
    """Modelo PCA con límite empírico: cuantil 1-alfa del SPE por validación cruzada.

    El límite teórico de Box supone muestras independientes y SPE fuera de muestra;
    con datos de proceso autocorrelacionados y ajuste en la misma ventana resulta
    demasiado estrecho. El cociente límite empírico / límite de Box (`factor`) se
    conserva para los modelos que se actualizan (P1-P3)."""
    mod = ModeloPCA.ajustar(X, alfa=alfa)
    spe_cv = spe_validacion_cruzada(X)
    lim = float(np.quantile(spe_cv, 1 - alfa))
    mod.factor = lim / max(mod.limite_box, EPS)
    mod.limite = lim
    return mod, spe_cv


def limite_box(residuales: np.ndarray, alfa: float = ALFA) -> float:
    """Límite del SPE por la aproximación g·χ²_h (Box, 1954; Nomikos & MacGregor, 1995)."""
    t1, t2 = residuales.sum(), (residuales ** 2).sum()
    if t1 < EPS or t2 < EPS:
        return EPS
    g, h = t2 / t1, t1 ** 2 / t2
    return float(g * stats.chi2.ppf(1 - alfa, h))


# ==============================================================================
# Alarmas con persistencia
# ==============================================================================
def alarmas_persistentes(excede: np.ndarray, r: int = PERSISTENCIA) -> np.ndarray:
    """Vector booleano: True en t si excede[t-r+1..t] son todos True."""
    e = np.asarray(excede, dtype=np.int32)
    c = np.convolve(e, np.ones(r, dtype=np.int32), mode="full")[:len(e)]
    return c >= r


def primera_alarma(excede: np.ndarray, desde: int, r: int = PERSISTENCIA) -> int:
    """Primer instante t >= desde + r - 1 con r excesos consecutivos que empiezan en >= desde.
    Devuelve -1 si no hay alarma."""
    e = np.asarray(excede, dtype=bool).copy()
    e[:desde] = False
    idx = np.flatnonzero(alarmas_persistentes(e, r))
    return int(idx[0]) if idx.size else -1


def contar_alarmas(excede: np.ndarray, ini: int, fin: int, r: int = PERSISTENCIA) -> int:
    """Número de alarmas (inicios de tramos persistentes) en [ini, fin)."""
    if fin <= ini:
        return 0
    a = alarmas_persistentes(np.asarray(excede[ini:fin], dtype=bool), r)
    return int(np.sum(a[1:] & ~a[:-1]) + a[0]) if a.size else 0


# ==============================================================================
# Bloques de log SPE (evidencia temporal)
# ==============================================================================
def medias_bloque(y: np.ndarray, L: int) -> np.ndarray:
    n = len(y) // L
    return y[:n * L].reshape(n, L).mean(1) if n else np.empty(0)


def longitud_bloque(y_ref: np.ndarray, l_max: int | None = None) -> int:
    """Menor L con autocorrelación de orden 1 de las medias de bloque < AUTOCORR_MAX."""
    tope = max(1, len(y_ref) // MIN_BLOQUES_REF)
    l_max = tope if l_max is None else max(1, min(l_max, tope))
    for L in range(1, l_max + 1):
        b = medias_bloque(y_ref, L)
        if len(b) < MIN_BLOQUES_REF:
            break
        b = b - b.mean()
        den = np.dot(b, b)
        if den < EPS or np.dot(b[1:], b[:-1]) / den < AUTOCORR_MAX:
            return L
    return l_max


def autocorrelacion_bloques(y_ref: np.ndarray, L: int) -> float:
    """Autocorrelación de orden 1 de las medias de bloque (NaN si hay < 5 bloques)."""
    b = medias_bloque(y_ref, L)
    if len(b) < 5:
        return float("nan")
    b = b - b.mean()
    den = np.dot(b, b)
    return float(np.dot(b[1:], b[:-1]) / den) if den > EPS else 0.0


def referencia_bloques(y_ref: np.ndarray, L: int) -> tuple[float, float]:
    """Media y desviación de las medias de bloque de log SPE en operación normal."""
    b = medias_bloque(y_ref, L)
    return float(b.mean()), float(max(b.std(ddof=1), 1e-6))


# ==============================================================================
# Modelos adaptativos de referencia
# ==============================================================================
def simular_recursivo(X: np.ndarray, fin_entreno: int, U: int, mu: float, congelar: bool,
                      desde: int, r: int = PERSISTENCIA) -> dict:
    """PCA recursivo (Li et al., 2000): media y covarianza con factor de olvido `mu`,
    actualizadas cada U muestras.

    congelar=False  -> P1: se actualiza con todas las muestras, haya o no alarma.
    congelar=True   -> P2: solo se actualiza con muestras bajo el límite.
    La simulación se detiene en la primera alarma persistente con t >= desde.
    """
    T = len(X)
    mod, _ = ajustar_calibrado(X[:fin_entreno])
    f = mod.factor
    m, C = mod.media.copy(), mod.cov.copy()
    excede = np.zeros(T, dtype=bool)
    act_post = 0          # actualizaciones que usaron datos con t >= desde (antes de la alarma)
    racha = 0
    for s in range(fin_entreno, T, U):
        blk = X[s:s + U]
        e = mod.spe(blk) > mod.limite
        excede[s:s + len(blk)] = e
        for k, v in enumerate(e):                      # ¿alarma persistente dentro del bloque?
            racha = racha + 1 if v else 0
            if racha >= r and s + k >= desde + r - 1:
                return dict(t_alarma=s + k, act_post=act_post, excede=excede)
        usar = blk[~e] if congelar else blk
        if len(usar) >= 2:
            m_nueva = mu * m + (1 - mu) * usar.mean(0)
            d = m_nueva - m
            D = usar - m_nueva
            C = mu * (C + np.outer(d, d)) + (1 - mu) * (D.T @ D) / len(usar)
            m = m_nueva
            mod = ModeloPCA(m, C, factor=f)
            if s + len(blk) > desde:
                act_post += 1
    return dict(t_alarma=-1, act_post=act_post, excede=excede)


def simular_ventana(X: np.ndarray, fin_entreno: int, U: int, N: int, W: int,
                    desde: int, r: int = PERSISTENCIA) -> dict:
    """PCA de ventana móvil con horizonte N (Wang et al., 2005): en el instante s se
    monitorea con el modelo identificado con las últimas W muestras bajo control
    anteriores a s - N. Se actualiza cada U muestras."""
    T = len(X)
    en_control = np.zeros(T, dtype=bool)
    en_control[:fin_entreno] = True
    excede = np.zeros(T, dtype=bool)
    act_post, racha = 0, 0
    ultimo = None
    mod, _ = ajustar_calibrado(X[:fin_entreno])
    f = mod.factor
    for s in range(fin_entreno, T, U):
        idx = np.flatnonzero(en_control[:max(0, s - N)])[-W:]
        if len(idx) >= max(10, X.shape[1] + 2) and (ultimo is None or idx[-1] != ultimo):
            mod = ModeloPCA.ajustar(X[idx], factor=f)
            ultimo = idx[-1]
            if idx[-1] >= desde:
                act_post += 1
        blk = X[s:s + U]
        e = mod.spe(blk) > mod.limite
        excede[s:s + len(blk)] = e
        for k, v in enumerate(e):
            racha = racha + 1 if v else 0
            if racha >= r and s + k >= desde + r - 1:
                return dict(t_alarma=s + k, act_post=act_post, excede=excede)
        en_control[s:s + len(blk)] = ~e
    return dict(t_alarma=-1, act_post=act_post, excede=excede)


def detecciones_adwin(spe: np.ndarray, ini: int, delta: float) -> np.ndarray:
    """Instantes (>= ini) en que ADWIN (implementación BibMon, clock=1) detecta un cambio en el SPE."""
    det = bibmon_nnv.ADWIN(delta=delta, clock=1)
    out = []
    for t in range(ini, len(spe)):
        det.update(float(spe[t]))
        if det.drift_detected:
            out.append(t)
    return np.asarray(out, dtype=int)


# ==============================================================================
# Evidencia espacial: contribuciones NNV e índice de dispersión
# ==============================================================================
def referencia_nnv(mod: ModeloPCA, X: np.ndarray, spe: np.ndarray, ini: int, fin: int) -> np.ndarray:
    """Valor normal de referencia como en run_nnv_analysis de BibMon: media móvil
    exponencial (EMA_NNV) de las muestras estandarizadas bajo el límite."""
    ref = np.zeros(X.shape[1])
    Z = mod.estandarizar(X[ini:fin])
    for z, s in zip(Z, spe[ini:fin]):
        if s <= mod.limite:
            ref = (1 - EMA_NNV) * ref + EMA_NNV * z
    return ref


def contribuciones_nnv(mod: ModeloPCA, X_alarma: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Contribuciones NNV normalizadas (BibMon.compute_nnv_contributions), promediadas
    sobre las muestras de la alarma."""
    c = bibmon_nnv.compute_nnv_contributions(mod.reconstruir, mod.estandarizar(X_alarma), reference_values=ref)
    return c.mean(0)


def indice_dispersion(c: np.ndarray) -> float:
    """S = (||c||_1/||c||_2 - 1)/(sqrt(m) - 1) en [0, 1]: 0 si una sola variable
    explica la desviación, 1 si todas contribuyen por igual."""
    c = np.abs(np.asarray(c, dtype=float))
    m, n2 = len(c), np.linalg.norm(c)
    if n2 < EPS or m < 2:
        return float("nan")
    return float((c.sum() / n2 - 1) / (np.sqrt(m) - 1))
