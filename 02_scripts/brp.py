"""Evidencia temporal y política BRP (secciones 3-5 del manuscrito).

Trabaja con la trayectoria z_1..z_n de medias de bloque de log SPE después de la
alarma, estandarizadas con la referencia normal (unidades adimensionales).

  F (falla progresiva):  z_j = alfa + beta * j                + e_j
  D (deriva legítima):   z_j = alfa + gamma * (1 - phi**j)    + e_j,  phi = exp(-1/T_b)
  e ~ N(0, sigma2_H * R), R_ij = rho**|i-j|  (AR(1) entre bloques; rho = 0 da e iid)

La varianza residual depende de la hipótesis (sigma2_F != sigma2_D): una falla
perturba el proceso y los lazos de control, y la trayectoria del SPE es más
irregular; un cambio de operación planificado (rampa de set-point, transición)
avanza de forma suave. Sin esta diferencia, una rampa de set-point más larga que
el horizonte es indistinguible de una falla progresiva por la forma de la media
(verificado en el TEP: AUC 0,37 con varianza común frente a 0,94 con varianza por
hipótesis, a 10 bloques).

Verosimilitud marginal cerrada (Bishop 2006, sec. 3.3):
  y | H ~ N(X m, sigma2 R + X V X^T)
El factor de Bayes log BF_n = log p(y_1:n | F) - log p(y_1:n | D) con D mezclado
uniformemente sobre la grilla de T_b.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

GRILLA_TB_BASE = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)   # constante de tiempo en bloques
VAR_ALFA = 100.0          # previa difusa del intercepto (desv. 10), centrada en z_1
FRAC_TRANSICION = 0.95    # fin de la transición: 1 - phi^j >= 0,95
LOG2PI = np.log(2 * np.pi)


@dataclass
class Previas:
    m_beta: float
    v_beta: float
    m_gamma: float
    v_gamma: float
    grilla_tb: tuple = GRILLA_TB_BASE
    sigma2_F: float = 1.0
    sigma2_D: float = 1.0
    rho: float = 0.0
    info: dict = field(default_factory=dict)

    def escalar(self, f_media: float = 1.0, f_var: float = 1.0, f_tb: float = 1.0,
                homocedastica: bool = False) -> "Previas":
        """Perturbación para el análisis de sensibilidad. homocedastica=True usa una
        varianza residual común (el modelo original, sin la señal de irregularidad)."""
        s_comun = float(np.sqrt(self.sigma2_F * self.sigma2_D))
        return replace(self, m_beta=self.m_beta * f_media, m_gamma=self.m_gamma * f_media,
                       v_beta=self.v_beta * f_var, v_gamma=self.v_gamma * f_var,
                       grilla_tb=tuple(t * f_tb for t in self.grilla_tb),
                       sigma2_F=s_comun if homocedastica else self.sigma2_F,
                       sigma2_D=s_comun if homocedastica else self.sigma2_D)


# ------------------------------------------------------------------------------
def _ajuste_mco(z: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """MCO de z sobre [1, x]: devuelve (pendiente, SRC)."""
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    src = float(np.sum((z - A @ coef) ** 2))
    return float(coef[1]), src


def calibrar_previas(tray_F: list[np.ndarray], tray_D: list[np.ndarray], rho: float,
                     min_bloques: int = 4) -> Previas:
    """Bayes empírico con episodios de ENTRENAMIENTO (seccion 5 del manuscrito):
    - beta: media y varianza de las pendientes MCO de las fallas;
    - gamma y T_b: ajuste del modelo D (mejor T_b de la grilla base) en las derivas;
      la grilla de T_b se restringe al rango entre los percentiles 10 y 90 elegidos;
    - sigma2_F, sigma2_D: mediana de la varianza residual de cada modelo ajustado
      a los episodios de su propia clase."""
    betas, gammas, tbs, res_F, res_D = [], [], [], [], []
    for z in tray_F:
        if len(z) < min_bloques:
            continue
        j = np.arange(1, len(z) + 1, dtype=float)
        b, src_f = _ajuste_mco(z, j)
        betas.append(b)
        res_F.append(src_f / (len(z) - 2))
    for z in tray_D:
        if len(z) < min_bloques:
            continue
        j = np.arange(1, len(z) + 1, dtype=float)
        ajustes = [(_ajuste_mco(z, 1 - np.exp(-j / tb)), tb) for tb in GRILLA_TB_BASE]
        (g, src_d), tb = min(ajustes, key=lambda a: a[0][1])
        gammas.append(g)
        tbs.append(tb)
        res_D.append(src_d / (len(z) - 2))
    betas, gammas = np.asarray(betas), np.asarray(gammas)
    lo, hi = np.percentile(tbs, [10, 90]) if tbs else (min(GRILLA_TB_BASE), max(GRILLA_TB_BASE))
    grilla = tuple(t for t in GRILLA_TB_BASE if lo <= t <= hi) or GRILLA_TB_BASE
    return Previas(m_beta=float(betas.mean()), v_beta=float(max(betas.var(), 1e-3)),
                   m_gamma=float(gammas.mean()), v_gamma=float(max(gammas.var(), 1e-3)),
                   grilla_tb=grilla, sigma2_F=float(max(np.median(res_F), 1e-3)),
                   sigma2_D=float(max(np.median(res_D), 1e-3)), rho=float(rho),
                   info=dict(n_F=len(betas), n_D=len(gammas)))


def escala_residual(trayectorias: list[np.ndarray], min_bloques: int = 4) -> float:
    """Escala del ruido después de la alarma SIN etiquetas: mediana, sobre trayectorias,
    de la varianza residual del modelo (F o D con la mejor T_b) que mejor ajusta cada una.
    Sirve para recalibrar sigma2_F y sigma2_D en un proceso nuevo usando solo su
    historial de alarmas, sin saber cuáles fueron fallas."""
    v = []
    for z in trayectorias:
        z = np.asarray(z, dtype=float)
        if len(z) < min_bloques:
            continue
        j = np.arange(1, len(z) + 1, dtype=float)
        src = min([_ajuste_mco(z, j)[1]] + [_ajuste_mco(z, 1 - np.exp(-j / tb))[1] for tb in GRILLA_TB_BASE])
        v.append(src / (len(z) - 2))
    return float(max(np.median(v), 1e-6)) if v else 1.0


# ------------------------------------------------------------------------------
def _logpdf_gauss(y: np.ndarray, media: np.ndarray, S: np.ndarray) -> float:
    Lc = np.linalg.cholesky(S)
    r = np.linalg.solve(Lc, y - media)
    return float(-0.5 * (r @ r) - np.log(np.diag(Lc)).sum() - 0.5 * len(y) * LOG2PI)


def _log_marginal(y: np.ndarray, x: np.ndarray, m2: float, v2: float, sigma2: float, rho: float) -> float:
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    m = np.array([y[0], m2])
    V = np.diag([VAR_ALFA, v2])
    idx = np.arange(n)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return _logpdf_gauss(y, X @ m, sigma2 * R + X @ V @ X.T)


def trayectoria_log_bf(z: np.ndarray, pr: Previas) -> tuple[np.ndarray, np.ndarray]:
    """Para n = 1..len(z): log BF_n y fin estimado de la transición j_s(n) (en bloques)."""
    z = np.asarray(z, dtype=float)
    tbs = np.asarray(pr.grilla_tb, dtype=float)
    lbf = np.full(len(z), np.nan)
    js = np.zeros(len(z), dtype=int)
    for n in range(1, len(z) + 1):
        y = z[:n]
        j = np.arange(1, n + 1, dtype=float)
        lf = _log_marginal(y, j, pr.m_beta, pr.v_beta, pr.sigma2_F, pr.rho)
        ld = np.array([_log_marginal(y, 1 - np.exp(-j / tb), pr.m_gamma, pr.v_gamma, pr.sigma2_D, pr.rho)
                       for tb in tbs])
        ld_mix = np.logaddexp.reduce(ld) - np.log(len(tbs))
        lbf[n - 1] = lf - ld_mix
        phi = np.exp(-1 / tbs[int(np.argmax(ld))])
        js[n - 1] = int(np.ceil(np.log(1 - FRAC_TRANSICION) / np.log(phi)))
    return lbf, js


# ------------------------------------------------------------------------------
def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def decidir(LBF: np.ndarray, OK: np.ndarray, lS: np.ndarray, pi0: float, omega: float,
            p_estrella: float, d_L: float, d_U: float) -> tuple[np.ndarray, np.ndarray]:
    """Política secuencial de dos umbrales, vectorizada sobre episodios.

    LBF  (E, n_max) log BF_n para n = 1..n_max, NaN donde no hay bloque;
    OK   (E, n_max) True si se permite declarar R en el bloque n;
    lS   (E,)      log f_F(S)/f_D(S) (0 si no se usa);
    Umbrales en log-odds alrededor de p*: logit p_U = logit p* + d_U, logit p_L = logit p* - d_L
    (d = inf: ese umbral nunca se alcanza y se espera hasta la decisión forzada).

    La regla se evalúa también en n = 0, en el instante de la alarma, solo con la
    previa (y S): si la evidencia a priori ya decide, se actúa sin esperar
    (proposición 1). Devuelve accion (E,) con 1 = I, 0 = R, y n_dec (E,) = bloques
    esperados antes de decidir (0 = en el instante de la alarma).
    """
    E = LBF.shape[0]
    LB0 = np.column_stack([np.zeros(E), LBF])
    OK0 = np.column_stack([np.ones(E, dtype=bool), OK])
    lo = logit(pi0) + LB0 + omega * lS[:, None]
    lps = float(logit(p_estrella))
    hay = ~np.isnan(lo)
    golpe_I = hay & (lo >= lps + d_U)
    golpe_R = hay & (lo <= lps - d_L) & OK0
    golpe = golpe_I | golpe_R
    alguno = golpe.any(1)
    primero = np.argmax(golpe, 1)
    ultimo = hay.sum(1) - 1                       # índice del último bloque disponible
    lo_final = lo[np.arange(E), ultimo]
    accion = np.where(alguno, golpe_I[np.arange(E), primero], lo_final > lps).astype(int)
    n_dec = np.where(alguno, primero, ultimo)
    return accion, n_dec
