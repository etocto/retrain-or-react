"""Correcciones metodológicas pedidas en la revisión de JPC (JPROCONT-D-26-01014).

No modifica brp.py: lo importa y agrega las tres correcciones del Revisor 1, para
poder correr la versión publicada y la corregida con el mismo código y compararlas.

  R1.3  Uso doble de z_1. En brp.py la previa del intercepto está centrada en z_1 y
        z_1 entra además en la verosimilitud (previa dependiente de los datos).
        Aquí el factor de Bayes se calcula con la densidad CONDICIONAL
            p(z_2..z_n | z_1, H) = p(z_1..z_n | H) / p(z_1 | H),
        con una previa del intercepto que no depende de los datos (media 0, varianza
        VAR_ALFA_COND, difusa). El primer bloque fija el nivel y no aporta evidencia
        sobre la hipótesis: BF_1 = 1.

  R1.4  Población de pi0. En el costo J, pi0 es la proporción de fallas entre los
        episodios de cambio (con o sin alarma). La previa que corresponde en el
        instante de la alarma es la proporción de fallas ENTRE LAS ALARMAS:
            pi0_A = pi0 d_F / (pi0 d_F + (1 - pi0) d_D),
        con d_F y d_D las tasas de detección del monitor (estimadas en entrenamiento).

  R1.2  Regla de empate. La Proposición 1 interviene si y solo si p > p*. Aquí la
        política secuencial usa la misma convención en todos los pasos:
            I  si logit p_n >  logit p* + d_U
            R  si logit p_n <= logit p* - d_L
        y la decisión forzada en n_max interviene si y solo si p > p*.

  R1.7  phi = exp(-1/T_b) (definido aquí y en el texto).
"""
from __future__ import annotations

import numpy as np

import brp

VAR_ALFA_COND = 1.0e4      # previa difusa del intercepto (desv. 100), centrada en 0
LOG_EPS = 1e-300


def _log_marginal_previa_fija(y: np.ndarray, x: np.ndarray, m2: float, v2: float,
                              sigma2: float, rho: float) -> float:
    """log p(y | H) con previa del intercepto N(0, VAR_ALFA_COND), independiente de los datos."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    m = np.array([0.0, m2])
    V = np.diag([VAR_ALFA_COND, v2])
    idx = np.arange(n)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return brp._logpdf_gauss(y, X @ m, sigma2 * R + X @ V @ X.T)


def trayectoria_log_bf_condicional(z: np.ndarray, pr: brp.Previas) -> tuple[np.ndarray, np.ndarray]:
    """Para n = 1..len(z): log BF_n = log p(z_2:n | z_1, F) - log p(z_2:n | z_1, D),
    y el fin estimado de la transición j_s(n) (misma definición que brp.py)."""
    z = np.asarray(z, dtype=float)
    tbs = np.asarray(pr.grilla_tb, dtype=float)
    lbf = np.full(len(z), np.nan)
    js = np.zeros(len(z), dtype=int)
    if len(z) == 0:
        return lbf, js
    # densidades del primer bloque (denominador de la condicional)
    y1 = z[:1]
    lf1 = _log_marginal_previa_fija(y1, np.array([1.0]), pr.m_beta, pr.v_beta, pr.sigma2_F, pr.rho)
    ld1 = np.array([_log_marginal_previa_fija(y1, np.array([1 - np.exp(-1 / tb)]), pr.m_gamma,
                                              pr.v_gamma, pr.sigma2_D, pr.rho) for tb in tbs])
    ld1_mix = np.logaddexp.reduce(ld1) - np.log(len(tbs))
    for n in range(1, len(z) + 1):
        y = z[:n]
        j = np.arange(1, n + 1, dtype=float)
        lf = _log_marginal_previa_fija(y, j, pr.m_beta, pr.v_beta, pr.sigma2_F, pr.rho)
        ld = np.array([_log_marginal_previa_fija(y, 1 - np.exp(-j / tb), pr.m_gamma, pr.v_gamma,
                                                 pr.sigma2_D, pr.rho) for tb in tbs])
        ld_mix = np.logaddexp.reduce(ld) - np.log(len(tbs))
        lbf[n - 1] = (lf - lf1) - (ld_mix - ld1_mix)
        phi = np.exp(-1 / tbs[int(np.argmax(ld))])          # phi = exp(-1/T_b), moda posterior de T_b
        js[n - 1] = int(np.ceil(np.log(1 - brp.FRAC_TRANSICION) / np.log(phi)))
    return lbf, js


def previa_en_alarma(pi0: float, d_F: float, d_D: float) -> float:
    """Proporción de fallas entre las alarmas, dada la proporción entre episodios (pi0)
    y las tasas de detección del monitor."""
    num = pi0 * d_F
    return float(num / max(num + (1 - pi0) * d_D, 1e-12))


def decidir(LBF: np.ndarray, OK: np.ndarray, lS: np.ndarray, pi0: float, omega: float,
            p_estrella: float, d_L: float, d_U: float, estricta: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Igual que brp.decidir, con la regla de empate elegida.

    estricta=True  -> I si logit p > logit p* + d_U (convención de la Proposición 1).
    estricta=False -> I si logit p >= logit p* + d_U (versión enviada, brp.decidir).
    """
    if not estricta:
        return brp.decidir(LBF, OK, lS, pi0, omega, p_estrella, d_L, d_U)
    E = LBF.shape[0]
    LB0 = np.column_stack([np.zeros(E), LBF])
    OK0 = np.column_stack([np.ones(E, dtype=bool), OK])
    lo = brp.logit(pi0) + LB0 + omega * lS[:, None]
    lps = float(brp.logit(p_estrella))
    hay = ~np.isnan(lo)
    golpe_I = hay & (lo > lps + d_U)
    golpe_R = hay & (lo <= lps - d_L) & OK0
    golpe = golpe_I | golpe_R
    alguno = golpe.any(1)
    primero = np.argmax(golpe, 1)
    ultimo = hay.sum(1) - 1
    lo_final = lo[np.arange(E), ultimo]
    accion = np.where(alguno, golpe_I[np.arange(E), primero], lo_final > lps).astype(int)
    n_dec = np.where(alguno, primero, ultimo)
    return accion, n_dec
