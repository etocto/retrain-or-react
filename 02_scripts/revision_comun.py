"""Funciones comunes de la revisión de JPC (PT2 en adelante).

Reproduce la cadena de 05_evaluar.py (calibración en TEP-entrenamiento, costos, métricas,
calibración de umbrales por celda) en una forma reutilizable, con la versión elegida en
el PT1 (enviada o corregida). No escribe nada por sí solo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import brp
import brp_v2

RAIZ = Path(__file__).resolve().parent.parent
DIR_ENT = RAIZ / "03_resultados" / "02_politicas"
DIR_REVISION = RAIZ / "03_resultados" / "05_revision"

# --- Mismos parámetros que 05_evaluar.py ----------------------------------------
C_FA, C_I, C_R = 1.0, 1.0, 0.2
T_M_BLOQUES = 50
C_D_BLOQUE = 0.01
ETA_BASE = 1.0
KAPPAS = (1, 2, 5, 10, 20, 50, 100)
PI0S = (0.05, 0.1, 0.2, 0.3, 0.5)
KAPPA_BASE, PI0_BASE = 10, 0.2
KAPPA_SENS, PI0_SENS = 10, 0.1
GRILLA_D = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, np.inf)
OMEGA = {"P6": 0.0, "P7": 1.0}
LIMITE_LS = 5.0
PERIODO_H = {"TEP": 0.05, "3W": 1 / 60, "CSTR": 1 / 60}
COLUMNAS_E = ["id", "fuente", "clase", "subtipo", "conjunto", "inicio", "tau0", "L", "T"]
POLITICAS = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"]
SIMPLES = POLITICAS[:6]
CONJUNTOS = ["TEP-train", "TEP-val", "TEP-test", "3W", "3W-recal"]
NOMBRES = {"P0": "Static", "P1": "Always adapt", "P2": "Freeze on alarm", "P3": "MWPCA (N)",
           "P4": "ADWIN retrain", "P5": "Contribution (S)", "P6": "BRP-T", "P7": "BRP-TS",
           "PR": "Retrain on alarm (static monitor)"}

VERSIONES = {  # nombre: (z1 condicional, previa en la alarma, empate estricto)
    "V0_original": (False, False, False),
    "V4_corregida": (True, True, True),
}


# ==============================================================================
# Costos y métricas (idénticos a 05_evaluar.py)
# ==============================================================================
def costos(d: pd.DataFrame, kappa: float, eta: float = ETA_BASE) -> np.ndarray:
    C_M = C_I + kappa * C_FA
    c_F = C_M / T_M_BLOQUES
    acc = d["accion"].to_numpy()
    t_dec = d["t_dec"].to_numpy(float)
    ini, tau, L, T = (d[c].to_numpy(float) for c in ("inicio", "tau0", "L", "T"))
    decidio = acc != "ninguna"
    falla = d["clase"].to_numpy() == "falla"
    t_fin = np.where(decidio, t_dec, T)
    t_senal = np.where((tau >= 0) & (tau < t_fin), tau, t_fin)
    d_oculta = np.clip(t_senal - ini, 0, None) / L
    d_diag = np.clip(t_fin - t_senal, 0, None) / L
    c_falla = c_F * (d_oculta + eta * d_diag) + np.where(acc == "I", C_I, C_M)
    w = np.where(decidio & (tau >= 0), np.clip(t_dec - tau, 0, None), 0) / L
    c_deriva = np.select([acc == "I", acc == "R"], [C_FA + C_R + C_D_BLOQUE * w, C_R + C_D_BLOQUE * w], 0.0)
    return np.where(falla, c_falla, c_deriva)


def costo_medio(d: pd.DataFrame, c: np.ndarray, pi0: float) -> float:
    t = pd.DataFrame(dict(clase=d["clase"].to_numpy(), subtipo=d["subtipo"].to_numpy(), c=c))
    m = t.groupby(["clase", "subtipo"]).c.mean().groupby(level=0).mean()
    return pi0 * float(m.get("falla", np.nan)) + (1 - pi0) * float(m.get("deriva", np.nan))


def metricas(d: pd.DataFrame, c: np.ndarray, pi0: float) -> dict:
    per = d["fuente"].map(PERIODO_H).to_numpy(float)
    f = (d["clase"] == "falla").to_numpy()
    acc = d["accion"].to_numpy()
    t = d["t_dec"].to_numpy(float)
    ret = (t - d["inicio"].to_numpy(float)) * per
    fI = f & (acc == "I")
    return dict(J=costo_medio(d, c, pi0),
                enmascaramiento=float(np.mean(acc[f] == "R")) if f.any() else np.nan,
                no_detectada=float(np.mean(acc[f] == "ninguna")) if f.any() else np.nan,
                interv_falsa=float(np.mean(acc[~f] == "I")) if (~f).any() else np.nan,
                retardo_h=float(np.median(ret[fI])) if fI.any() else np.nan)


def auc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)))


def odds_escalado(p: float, f: float) -> float:
    o = p / (1 - p) * f
    return float(o / (1 + o))


# ==============================================================================
@dataclass
class Contexto:
    version: str
    meta: pd.DataFrame
    reg: pd.DataFrame
    tray: dict
    E: pd.DataFrame                 # episodios de cambio + filas 3W-recal
    n_base: int                     # filas de E sin las de 3W-recal
    previas: brp.Previas
    rho: dict
    LBF: dict                       # {condicional (bool): matriz (filas de E x n_max)}
    lS: np.ndarray
    d_F: float
    d_D: float
    dec_fijas: pd.DataFrame         # decisiones de P0-P5 (todas las configuraciones) + PR
    escala3: np.ndarray
    fuente_cal: str = "TEP"         # fuente cuya partición train calibra todo
    _cache: dict = field(default_factory=dict)

    # --- versión -------------------------------------------------------------------
    @property
    def ajustes(self) -> tuple[bool, bool, bool]:
        return VERSIONES[self.version]

    def previa(self, pi0: float) -> float:
        return brp_v2.previa_en_alarma(pi0, self.d_F, self.d_D) if self.ajustes[1] else pi0

    @property
    def lbf(self) -> np.ndarray:
        return self.LBF[self.ajustes[0]]

    @property
    def ent(self) -> np.ndarray:
        return (self.E.conjunto == f"{self.fuente_cal}-train").to_numpy()

    # --- decisiones -------------------------------------------------------------------
    def decisiones_brp(self, kappa_p: float, prior: float, omega: float, dL: float, dU: float,
                       LBF: np.ndarray | None = None, lS: np.ndarray | None = None) -> pd.DataFrame:
        """kappa_p fija p* = 1/(1+kappa_p); prior es la previa en la alarma ya transformada."""
        LBF = self.lbf if LBF is None else LBF
        lS = self.lS if lS is None else lS
        a, n = brp_v2.decidir(LBF, np.ones_like(LBF, dtype=bool), lS, prior, omega,
                              1.0 / (1.0 + kappa_p), dL, dU, self.ajustes[2])
        tau = self.E.tau0.to_numpy()
        out = self.E[COLUMNAS_E].copy()
        out["accion"] = np.where(tau < 0, "ninguna", np.where(a == 1, "I", "R"))
        out["t_dec"] = np.where(tau < 0, -1, tau + n * self.E.L.to_numpy())
        out["n_dec"] = np.where(tau < 0, -1, n)
        return out

    def ajustar_brp(self, politica: str, kappa_cal: float, pi0_cal: float, kappa_eval: float | None = None,
                    grilla: tuple | None = None, omega: float | None = None,
                    LBF: np.ndarray | None = None) -> tuple[pd.DataFrame, tuple]:
        """Elige (d_L, d_U) en TEP-entrenamiento para la celda (kappa_cal, pi0_cal) y devuelve las
        decisiones con su costo evaluado con kappa_eval (por defecto, el mismo kappa_cal)."""
        omega = OMEGA[politica] if omega is None else omega
        grilla = GRILLA_D if grilla is None else grilla
        prior = self.previa(pi0_cal)
        ent = self.ent
        mejor, Jm, dm = None, np.inf, None
        for dL in grilla:
            for dU in grilla:
                dd = self.decisiones_brp(kappa_cal, prior, omega, dL, dU, LBF=LBF)
                c = costos(dd, kappa_cal)
                J = costo_medio(dd[ent], c[ent], pi0_cal)
                if J < Jm:
                    mejor, Jm, dm = (dL, dU), J, dd
        dm = dm.copy()
        dm["costo"] = costos(dm, kappa_cal if kappa_eval is None else kappa_eval)
        return dm, mejor

    def ajustar_fija(self, politica: str, kappa_cal: float, pi0_cal: float,
                     kappa_eval: float | None = None) -> tuple[pd.DataFrame, str]:
        dp = self.dec_fijas[self.dec_fijas.politica == politica].copy()
        dp["costo"] = costos(dp, kappa_cal)
        cal = dp[dp.conjunto == f"{self.fuente_cal}-train"]
        J_cfg = {cf: costo_medio(g, g.costo.to_numpy(), pi0_cal) for cf, g in cal.groupby("config")}
        mejor = min(J_cfg, key=J_cfg.get)
        g = dp[dp.config == mejor].copy()
        if kappa_eval is not None:
            g["costo"] = costos(g, kappa_eval)
        return g, mejor


def cargar(version: str = "V4_corregida", ent_dir: Path = DIR_ENT, meta: pd.DataFrame | None = None,
           reg: pd.DataFrame | None = None, tray: dict | None = None, verbose: bool = True,
           fuente_cal: str = "TEP") -> Contexto:
    """Carga las salidas de 04 y reproduce la calibración de 05 con la versión indicada.
    meta/reg/tray permiten pasar una simulación alternativa (p. ej. otro número de componentes).
    fuente_cal: fuente cuya partición 'train' calibra previas, d_F/d_D, S y umbrales (TEP por defecto;
    'CSTR' para la calibración nativa del reactor). Sin S válido (p. ej. kernel PCA), l_S = 0 y P5 no se define."""
    import joblib
    meta = pd.read_csv(ent_dir / "episodios_meta.csv") if meta is None else meta
    reg = pd.read_csv(ent_dir / "registros_politicas.csv") if reg is None else reg
    tray = joblib.load(ent_dir / "trayectorias.joblib") if tray is None else tray

    E = meta[meta.clase != "normal"].reset_index(drop=True)
    E["conjunto"] = np.where(E.fuente == "3W", "3W", E.fuente.astype(str) + "-" + E.particion.astype(str))
    ent0 = (E.conjunto == f"{fuente_cal}-train").to_numpy()
    rho = meta.groupby("fuente").rho_bloques.median().clip(0, 0.9).fillna(0).to_dict()
    zs = [np.asarray(tray[i]["z"], float) for i in E.id]
    zF = [z for z, e, c in zip(zs, ent0, E.clase) if e and c == "falla"]
    zD = [z for z, e, c in zip(zs, ent0, E.clase) if e and c == "deriva"]
    previas = brp.calibrar_previas(zF, zD, rho=rho.get(fuente_cal, 0.0))
    n_max = int(E.n_max.max())

    w3 = (E.fuente == "3W").to_numpy()
    E3 = E[w3].copy()
    E3["conjunto"] = "3W-recal"
    escala3 = np.ones(len(E3))
    if len(E3):
        s2_tep = brp.escala_residual([np.asarray(tray[i]["z"], float) for i in E.id[ent0]])
        for k in sorted(E3.pliegue.dropna().unique()):
            otros = E3.id[E3.pliegue != k]
            s2 = brp.escala_residual([np.asarray(tray[i]["z"], float) for i in otros])
            escala3[(E3.pliegue == k).to_numpy()] = s2 / s2_tep

    def matrices(filas: pd.DataFrame, condicional: bool, escala: np.ndarray | None = None) -> np.ndarray:
        LBF = np.full((len(filas), n_max), np.nan)
        fun = brp_v2.trayectoria_log_bf_condicional if condicional else brp.trayectoria_log_bf
        for k, (i, fuente) in enumerate(zip(filas.id, filas.fuente)):
            z = np.asarray(tray[i]["z"], float)
            if len(z) == 0:
                continue
            f = 1.0 if escala is None else float(escala[k])
            pr = brp.replace(previas, rho=rho.get(fuente, 0.0),
                             sigma2_F=previas.sigma2_F * f, sigma2_D=previas.sigma2_D * f)
            l, _ = fun(z, pr)
            LBF[k, :len(l)] = l
        return LBF

    LBF = {}
    for cond in (False, True):
        LBF[cond] = np.vstack([matrices(E, cond), matrices(E3, cond, escala3)])
        if verbose:
            print(f"  log BF_n (condicional en z_1 = {cond}) listo")

    S = E.S.to_numpy(float)
    okS = ent0 & ~np.isnan(S)
    lS = np.zeros(len(E))
    hay_S = min((okS & (E.clase == c).to_numpy()).sum() for c in ("falla", "deriva")) >= 3
    if hay_S:
        kdeF = stats.gaussian_kde(S[okS & (E.clase == "falla").to_numpy()])
        kdeD = stats.gaussian_kde(S[okS & (E.clase == "deriva").to_numpy()])
        m = ~np.isnan(S)
        lS[m] = np.clip(np.log(kdeF(S[m]) + 1e-300) - np.log(kdeD(S[m]) + 1e-300), -LIMITE_LS, LIMITE_LS)

    det = (E[ent0].assign(det=E.tau0[ent0] >= 0).groupby(["clase", "subtipo"]).det.mean()
           .groupby(level=0).mean())
    d_F, d_D = float(det["falla"]), float(det["deriva"])

    EE = pd.concat([E, E3], ignore_index=True)
    lS_all = np.concatenate([lS, lS[w3]])

    # Decisiones fijas P0-P5 (como en 05) y PR = reentrenar en cada alarma del monitor estático
    S0 = S[okS]
    umbrales_S = (np.concatenate([[-np.inf], np.unique(np.quantile(S0, np.linspace(0, 1, 21))), [np.inf]])
                  if hay_S else np.empty(0))
    base = reg[["id", "politica", "valor", "accion", "t_decision"]].rename(columns={"t_decision": "t_dec"})
    base["config"] = base["valor"].map(lambda v: "-" if pd.isna(v) else f"{v:g}")
    filas = [base.drop(columns="valor")]
    tau = E["tau0"].to_numpy()
    for s in umbrales_S:
        acc = np.where(tau < 0, "ninguna", np.where(S > s, "R", "I"))
        filas.append(pd.DataFrame(dict(id=E["id"], politica="P5", config=f"{s:.3f}", accion=acc, t_dec=tau)))
    filas.append(pd.DataFrame(dict(id=E["id"], politica="PR", config="-",
                                   accion=np.where(tau < 0, "ninguna", "R"), t_dec=tau)))
    dec = pd.concat(filas, ignore_index=True).merge(EE[COLUMNAS_E], on="id")

    return Contexto(version=version, meta=meta, reg=reg, tray=tray, E=EE, n_base=len(E), previas=previas,
                    rho=rho, LBF=LBF, lS=lS_all, d_F=d_F, d_D=d_D, dec_fijas=dec, escala3=escala3,
                    fuente_cal=fuente_cal)
