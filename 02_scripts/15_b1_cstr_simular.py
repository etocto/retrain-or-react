"""Revisión JPC — B1, paso 1: simulador del reactor continuo (CSTR) y episodios con verdad conocida.

Modelo (Yoon & MacGregor, 2001; especificación completa en Godoy et al., 2013, ec. 33 y tabla 5):

    F    = F_A + F_S,           C_A0 = (C_AA F_A + C_AS F_S) / F
    dC_A/dt = F/V (C_A0 - C_A) - k C_A,                     k = k0 exp(-E/(R T))
    dT/dt   = F/V (T0 - T) - a F_C^{3/2} / [(F_C + a F_C^{1/2} / (2 rho_C C_PC)) V rho C_P] (T - T_C)
              + (-dH_r)/(rho C_P) k C_A
    Q       = (-dH_r) V k C_A

  V = 1 m3, rho = rho_C = 1e6 g/m3, E/R = 8330.1 K, C_P = C_PC = 1 cal/(g K), k0 = 1e10,
  a = 1.678e6, dH_r = -1.3e7 cal/kmol.
  Control PI de T con F_C: dF_C/dt = K_C d(SP - T)/dt + K_C (SP - T)/T_I, K_C = -1.5, T_I = 5 min,
  sobre la temperatura MEDIDA (así un fallo del sensor de T se propaga por el lazo).
  Estado estacionario: T = 368.25 K, C_A = 0.8, F_C = 15, F_A = 0.1, F_S = 0.9, C_AA = 19.1, C_AS = 0.1,
  T0 = 370, T_C = 365 (comprobado: el balance de energía cierra).
  Perturbaciones AR(1) x_i(k) = phi_i x_i(k-1) + sigma_e,i e(k) en C_AA, F_S, C_AS, T0, T_C y ruido de
  medición gaussiano en las 10 variables (tabla 5 de Godoy et al., 2013). Muestreo: 1 min.
  Variables monitoreadas: x = [F_A, C_AA, F_S, C_AS, T0, T_C, F_C], y = [C_A, T, Q].

Decisiones NUESTRAS (no vienen de las fuentes; se declaran en el manuscrito):
  - Integración RK4 con paso 0.1 min, entradas constantes dentro de cada minuto; PI discreto en forma de
    velocidad cada minuto; F_C acotado a [0.5, 60] m3/min como salvaguarda física (no se activa en
    operación normal).
  - 300 min de calentamiento descartados; ventana de entrenamiento 500 min; el evento empieza en el
    minuto 700; cada corrida dura 1600 min.
  - Catálogo de cambios legítimos y sus magnitudes (fijadas antes de evaluar, ver abajo).

Fallas (clase 'falla'):
  abrupta        sesgo del sensor de T0 (+1.2/+2.4/+3.6 K; Godoy F.1 usa +2.4)
                 sesgo del sensor de T (+0.75/+1.5/+2.25 K; Godoy F.2 usa +1.5; se propaga por el PI)
  gradual        decaimiento del catalizador k0(t) = k0 r^t, r = 0.9995/0.999/0.998 (Godoy F.3: 0.999;
                 Pilario & Cao 2018, falla 1: exp(-0.0005 t))
                 ensuciamiento de la camisa a(t) = a exp(-delta t), delta = 0.0005/0.001/0.002 (Pilario &
                 Cao 2018, falla 2: 0.001)
  deriva_sensor  deriva del sensor de T: +delta t, delta = 0.005/0.01/0.05 K/min (Pilario, Cao & Shafiee
                 2019: 0.01; Pilario & Cao 2018, falla 8: 0.05)
Cambios legítimos (clase 'deriva'; el modelo debe reentrenarse):
  abrupta   escalón de consigna de T (-1, -0.5, +0.5, +1 K); escalón de producción F_A (x0.85, x1.15);
            cambio de grado de la alimentación C_AA (x0.95, x1.05)
  gradual   rampa de consigna de T (+-1 K en 60 y 120 min); rampa de F_A (x0.85, x1.15 en 120 min);
            rampa de C_AA (x0.95, x1.05 en 120 min)
  Las consignas se limitan a +-1 K porque con la sintonía fija del PI (Godoy et al., 2013) un cambio de
  -2 K satura F_C (media 58.7 m3/min frente al tope de 60) y uno de +2 K produce oscilaciones del lazo
  (verificado con 10 corridas): serían cambios que la planta real no ejecutaría con esa sintonía.
Normales: 30 corridas sin evento (para ARL0).

Particiones por corrida (semilla), como las fallas del TEP: 1-15 train, 16-20 val, 21-30 test.

Uso:
    python 02_scripts/15_b1_cstr_simular.py
    python 02_scripts/15_b1_cstr_simular.py --corridas 4      # prueba rápida

Salidas: 01_datos/processed/episodios/episodios_cstr.joblib (mismo formato que los del TEP) y
         03_resultados/05_revision/b1_cstr/fig_cstr_ejemplos.(pdf|png)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402

DIR_EPISODIOS = cfg.DIR_PROCESADOS / "episodios"
DIR_SAL = cfg.DIR_RESULTADOS / "05_revision" / "b1_cstr"
SEMILLA = 2026

# --- Parámetros del modelo (Godoy et al., 2013, ec. 33) ---------------------------------------
V, RHO, RHO_C, E_R, CP, CPC, K0, A_HT, DHR = 1.0, 1e6, 1e6, 8330.1, 1.0, 1.0, 1e10, 1.678e6, -1.3e7
KC, TI = -1.5, 5.0
NOM = dict(FA=0.1, CAA=19.1, FS=0.9, CAS=0.1, T0=370.0, TC=365.0)
SP0, CA_SS, T_SS, FC_SS = 368.25, 0.8, 368.25, 15.0
# Perturbaciones AR(1): (phi, sigma_e^2) — tabla 5
AR = dict(CAA=(0.9, 0.475e-1), FS=(0.9, 0.190e-2), CAS=(0.5, 1.875e-3), T0=(0.9, 0.475e-1), TC=(0.9, 0.475e-1))
# Ruido de medición sigma_m^2 — tabla 5
RUIDO = dict(FA=4.0e-6, CAA=1.0e-2, FS=4.0e-6, CAS=2.5e-5, T0=2.5e-3, TC=2.5e-3, FC=1.0e-2,
             CA=2.5e-5, T=4.0e-4, Q=1.0e3)
COLUMNAS = ["FA", "CAA", "FS", "CAS", "T0", "TC", "FC", "CA", "T", "Q"]

# --- Decisiones nuestras -----------------------------------------------------------------------
H_INT = 0.1                 # paso RK4 (min)
FC_MIN, FC_MAX = 0.5, 60.0
CALENTAMIENTO, FIN_ENTRENO, INICIO, T_TOTAL = 300, 500, 700, 1600


def escenarios() -> list[dict]:
    """Catálogo fijo de escenarios (clase, subtipo, mecanismo, parámetro)."""
    E = []
    for b in (1.2, 2.4, 3.6):
        E.append(dict(clase="falla", subtipo="abrupta", tipo="sesgo_T0", valor=b))
    for b in (0.75, 1.5, 2.25):
        E.append(dict(clase="falla", subtipo="abrupta", tipo="sesgo_T", valor=b))
    for r in (0.9995, 0.999, 0.998):
        E.append(dict(clase="falla", subtipo="gradual", tipo="catalizador", valor=r))
    for d in (0.0005, 0.001, 0.002):
        E.append(dict(clase="falla", subtipo="gradual", tipo="ensuciamiento", valor=d))
    for d in (0.005, 0.01, 0.05):
        E.append(dict(clase="falla", subtipo="deriva_sensor", tipo="deriva_T", valor=d))
    for s in (-1.0, -0.5, 0.5, 1.0):
        E.append(dict(clase="deriva", subtipo="abrupta", tipo="sp_T", valor=s, rampa=0))
    for f in (0.85, 1.15):
        E.append(dict(clase="deriva", subtipo="abrupta", tipo="prod_FA", valor=f, rampa=0))
    for f in (0.95, 1.05):
        E.append(dict(clase="deriva", subtipo="abrupta", tipo="grado_CAA", valor=f, rampa=0))
    for s in (-1.0, 1.0):
        for rp in (60, 120):
            E.append(dict(clase="deriva", subtipo="gradual", tipo="sp_T", valor=s, rampa=rp))
    for f in (0.85, 1.15):
        E.append(dict(clase="deriva", subtipo="gradual", tipo="prod_FA", valor=f, rampa=120))
    for f in (0.95, 1.05):
        E.append(dict(clase="deriva", subtipo="gradual", tipo="grado_CAA", valor=f, rampa=120))
    E.append(dict(clase="normal", subtipo="ninguno", tipo="normal", valor=0.0))
    return E


def _rampa(t_rel: float, dur: int) -> float:
    """Fracción del cambio aplicada t_rel minutos después del inicio (escalón si dur = 0)."""
    if t_rel < 0:
        return 0.0
    return 1.0 if dur == 0 else min(1.0, t_rel / dur)


def _derivadas(CA, T, Fc, u, k0, a_ht):
    F = u["FA"] + u["FS"]
    CA0 = (u["CAA"] * u["FA"] + u["CAS"] * u["FS"]) / F
    k = k0 * np.exp(-E_R / T)
    dCA = F / V * (CA0 - CA) - k * CA
    UA = a_ht * Fc ** 1.5 / (Fc + a_ht * Fc ** 0.5 / (2 * RHO_C * CPC))
    dT = F / V * (u["T0"] - T) - UA / (V * RHO * CP) * (T - u["TC"]) + (-DHR) / (RHO * CP) * k * CA
    return dCA, dT


def simular(esc: dict, semillas: list[int], idx: int) -> np.ndarray:
    """Simula len(semillas) corridas del escenario a la vez. Devuelve (R, T_TOTAL, 10) en float32."""
    R = len(semillas)
    rngs = [np.random.default_rng([SEMILLA, int(s), int(idx)]) for s in semillas]   # reproducible
    pasos = CALENTAMIENTO + T_TOTAL
    # Ruido precomputado: perturbaciones e(k) y medición m(k)
    e = {v: np.stack([g.standard_normal(pasos) for g in rngs]) for v in AR}
    m = {v: np.stack([g.standard_normal(pasos) for g in rngs]) for v in COLUMNAS}
    d = {v: np.zeros(R) for v in AR}
    CA, T, Fc = np.full(R, CA_SS), np.full(R, T_SS), np.full(R, FC_SS)
    e_prev = np.zeros(R)
    out = np.empty((R, T_TOTAL, len(COLUMNAS)), np.float32)
    tipo, val, dur = esc["tipo"], esc["valor"], esc.get("rampa", 0)
    for kk in range(pasos):
        t_rel = kk - CALENTAMIENTO - INICIO          # minutos desde el inicio del evento
        on = t_rel >= 0
        # perturbaciones AR(1)
        for v, (phi, s2) in AR.items():
            d[v] = phi * d[v] + np.sqrt(s2) * e[v][:, kk]
        u = {v: NOM[v] + (d[v] if v in d else 0.0) for v in NOM}
        sp, k0, a_ht = SP0, K0, A_HT
        if tipo == "sp_T":
            sp = SP0 + val * _rampa(t_rel, dur)
        elif tipo == "prod_FA":
            u["FA"] = NOM["FA"] * (1 + (val - 1) * _rampa(t_rel, dur))
        elif tipo == "grado_CAA":
            u["CAA"] = u["CAA"] + NOM["CAA"] * (val - 1) * _rampa(t_rel, dur)
        elif tipo == "catalizador" and on:
            k0 = K0 * val ** t_rel
        elif tipo == "ensuciamiento" and on:
            a_ht = A_HT * np.exp(-val * t_rel)
        # integración RK4 durante 1 min con F_C constante
        for _ in range(int(round(1 / H_INT))):
            k1 = _derivadas(CA, T, Fc, u, k0, a_ht)
            k2 = _derivadas(CA + H_INT / 2 * k1[0], T + H_INT / 2 * k1[1], Fc, u, k0, a_ht)
            k3 = _derivadas(CA + H_INT / 2 * k2[0], T + H_INT / 2 * k2[1], Fc, u, k0, a_ht)
            k4 = _derivadas(CA + H_INT * k3[0], T + H_INT * k3[1], Fc, u, k0, a_ht)
            CA = CA + H_INT / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            T = T + H_INT / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        Q = (-DHR) * V * k0 * np.exp(-E_R / T) * CA
        # mediciones
        med = {"FA": u["FA"], "CAA": u["CAA"], "FS": u["FS"], "CAS": u["CAS"], "T0": u["T0"], "TC": u["TC"],
               "FC": Fc, "CA": CA, "T": T, "Q": Q}
        med = {v: med[v] + np.sqrt(RUIDO[v]) * m[v][:, kk] for v in COLUMNAS}
        if tipo == "sesgo_T0" and on:
            med["T0"] = med["T0"] + val
        elif tipo == "sesgo_T" and on:
            med["T"] = med["T"] + val
        elif tipo == "deriva_T" and on:
            med["T"] = med["T"] + val * t_rel
        # control PI (forma de velocidad) sobre la T medida; F_C se aplica el minuto siguiente
        err = sp - med["T"]
        if kk == 0:
            e_prev = err
        Fc = np.clip(Fc + KC * ((err - e_prev) + err / TI), FC_MIN, FC_MAX)
        e_prev = err
        if kk >= CALENTAMIENTO:
            out[:, kk - CALENTAMIENTO, :] = np.column_stack([med[v] for v in COLUMNAS])
    return out


def particion(r: int) -> str:
    return "train" if r <= 15 else ("val" if r <= 20 else "test")


def construir(n_corridas: int) -> list[dict]:
    eps = []
    corridas = list(range(1, n_corridas + 1)) if n_corridas >= 30 else \
        sorted(set(np.linspace(1, 30, n_corridas).round().astype(int)))
    for j, esc in enumerate(escenarios()):
        t0 = time.time()
        X = simular(esc, corridas, j)
        for k, r in enumerate(corridas):
            nombre = f"CSTR_{esc['tipo']}_{esc['valor']:g}" + (f"_r{esc['rampa']}" if esc.get("rampa") else "") + f"_run{r:02d}"
            eps.append(dict(X=X[k], columnas=COLUMNAS, fin_entreno=FIN_ENTRENO, inicio=INICIO,
                            clase=esc["clase"], subtipo=esc["subtipo"], fuente="CSTR", particion=particion(r),
                            tipo_cstr=esc["tipo"], valor_cstr=esc["valor"], t_rampa=esc.get("rampa", 0),
                            corrida=r, id=nombre))
        print(f"  escenario {j + 1:2d}/{len(escenarios())} {esc['tipo']:>13s} {esc['valor']:<7g} "
              f"({time.time() - t0:.1f} s)")
    return eps


def chequeo_estacionario() -> dict:
    """Residuos de las derivadas en el estado estacionario nominal (deben ser ~0)."""
    u = dict(NOM)
    dCA, dT = _derivadas(np.array([CA_SS]), np.array([T_SS]), np.array([FC_SS]), u, K0, A_HT)
    return dict(dCA_dt=float(dCA[0]), dT_dt=float(dT[0]))


def figura(eps: list[dict], sal: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    elegir = [("normal", None), ("catalizador", 0.999), ("ensuciamiento", 0.001), ("sesgo_T", 1.5),
              ("sp_T", 2.0), ("grado_CAA", 1.05)]
    fig, axs = plt.subplots(3, 1, figsize=(6.6, 6.0), sharex=True)
    for tipo, v in elegir:
        e = next((x for x in eps if x["tipo_cstr"] == tipo and (v is None or abs(x["valor_cstr"] - v) < 1e-12)
                  and x.get("t_rampa", 0) == 0), None)
        if e is None:
            continue
        t = np.arange(len(e["X"]))
        etiqueta = tipo if v is None else f"{tipo} {v:g}"
        for ax, var in zip(axs, ("T", "CA", "FC")):
            ax.plot(t, e["X"][:, COLUMNAS.index(var)], linewidth=0.6, label=etiqueta)
    for ax, var, u in zip(axs, ("T", "CA", "FC"), ("K", "kmol/m$^3$", "m$^3$/min")):
        ax.axvline(INICIO, color="#8a8984", linewidth=0.8, linestyle="--")
        ax.axvline(FIN_ENTRENO, color="#8a8984", linewidth=0.6, linestyle=":")
        ax.set_ylabel(f"{var} ({u})")
    axs[0].legend(fontsize=6.5, ncol=3, frameon=False)
    axs[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    sal.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(sal / f"fig_cstr_ejemplos.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    import joblib
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corridas", type=int, default=30)
    args = p.parse_args()
    t0 = time.time()
    print("CSTR (Yoon & MacGregor, 2001; parámetros de Godoy et al., 2013)")
    ch = chequeo_estacionario()
    print(f"  chequeo del estado estacionario: dC_A/dt = {ch['dCA_dt']:.4f}, dT/dt = {ch['dT_dt']:.4f} "
          f"(términos del balance de energía ~ 15-17 K/min)")
    eps = construir(args.corridas)
    DIR_EPISODIOS.mkdir(parents=True, exist_ok=True)
    sufijo = "" if args.corridas >= 30 else f"_prueba{args.corridas}"
    joblib.dump(eps, DIR_EPISODIOS / f"episodios_cstr{sufijo}.joblib", compress=3)
    figura(eps, DIR_SAL)
    tab = pd.DataFrame([{k: v for k, v in e.items() if k not in ("X", "columnas")} for e in eps])
    DIR_SAL.mkdir(parents=True, exist_ok=True)
    tab.to_csv(DIR_SAL / f"episodios_cstr_resumen{sufijo}.csv", index=False)
    # Rango de operación normal (ventana de entrenamiento) para el texto del manuscrito
    Xn = np.concatenate([e["X"][:FIN_ENTRENO] for e in eps if e["clase"] == "normal"])
    rango = pd.DataFrame(dict(media=Xn.mean(0), desv=Xn.std(0)), index=COLUMNAS)
    rango.to_csv(DIR_SAL / f"cstr_operacion_normal{sufijo}.csv")
    print("\nOperación normal (media y desviación en la ventana de entrenamiento):")
    print(rango.round(4).to_string())
    print("\nEpisodios por clase, subtipo y partición:")
    print(tab.groupby(["clase", "subtipo", "particion"]).size().to_string())
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Episodios en {DIR_EPISODIOS}")


if __name__ == "__main__":
    main()
