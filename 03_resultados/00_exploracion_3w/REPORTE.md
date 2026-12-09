# Exploración del 3W Dataset (instancias reales)

- Instancias reales analizadas: **1119** de **40** pozos
- Horas totales con datos: **9,131 h**
- Duración por instancia (mediana / p90): **5.9 h / 6.0 h**
- Paso de muestreo mediano: **1 s**

## P1. Instancias por tipo de evento

|                                   |   instancias |   pozos |   horas |
|:----------------------------------|-------------:|--------:|--------:|
| (0, 'Normal')                     |          594 |       9 |  3377.1 |
| (1, 'Abrupt Increase of BSW')     |            4 |       3 |    65.8 |
| (2, 'Spurious Closure of DHSV')   |           22 |       7 |    76.9 |
| (3, 'Severe Slugging')            |           32 |       2 |   190.1 |
| (4, 'Flow Instability')           |          343 |       7 |  1024.8 |
| (5, 'Rapid Productivity Loss')    |           11 |       3 |   122.1 |
| (6, 'Quick Restriction in PCK')   |            6 |       2 |    21.5 |
| (7, 'Scaling in PCK')             |           36 |       6 |  2184.7 |
| (8, 'Hydrate in Production Line') |           14 |       9 |  1335.8 |
| (9, 'Hydrate in Service Line')    |           57 |      15 |   732   |

## P2. Composición de etiquetas en instancias con falla

| evento                     |   frac_normal |   frac_transitorio |   frac_falla_estable |   horas_normales_previas |
|:---------------------------|--------------:|-------------------:|---------------------:|-------------------------:|
| Abrupt Increase of BSW     |         0.633 |              0.27  |                0.045 |                   13.104 |
| Flow Instability           |         0     |              0     |                0.665 |                    1     |
| Hydrate in Production Line |         0.197 |              0.763 |                0.029 |                   14.914 |
| Hydrate in Service Line    |         0.829 |              0     |                0     |                    6.051 |
| Quick Restriction in PCK   |         0.363 |              0.092 |                0.046 |                    2.145 |
| Rapid Productivity Loss    |         0.186 |              0.57  |                0.015 |                    3.086 |
| Scaling in PCK             |         0.116 |              0.851 |                0     |                    7.464 |
| Severe Slugging            |         0     |              0     |                0.833 |                    1     |
| Spurious Closure of DHSV   |         0.331 |              0.267 |                0.004 |                    1.985 |

## P3. Encadenamiento temporal (brecha máxima entre instancias: 1.0 h)

- Cadenas formadas: **200**
- Cadenas con ≥ 24 h de extensión: **95**
- Cadenas con normal seguida de falla: **3** (con falla gradual: **0**)

Las 10 cadenas más largas:

| pozo       |   n_instancias |   span_h |   horas_con_datos | clases                                                                                                                                                      |
|:-----------|---------------:|---------:|------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WELL-00002 |             78 |   388.98 |            462.78 | 0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0 |
| WELL-00002 |             45 |   225.99 |            268.44 | 0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0                                                                   |
| WELL-00002 |             43 |   215.98 |            256.43 | 0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0                                                                       |
| WELL-00022 |              1 |   213.42 |            213.42 | 7                                                                                                                                                           |
| WELL-00001 |             40 |   200.95 |            238.92 | 0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0                                                                             |
| WELL-00025 |              1 |   200.61 |            200.61 | 8                                                                                                                                                           |
| WELL-00027 |              1 |   189.01 |            189    | 8                                                                                                                                                           |
| WELL-00006 |             34 |   170.98 |            202.63 | 0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0                                                                                         |
| WELL-00026 |              1 |   162.83 |            162.83 | 8                                                                                                                                                           |
| WELL-00022 |              1 |   156.03 |            156.03 | 7                                                                                                                                                           |

## P4. Estados operativos

- Instancias normales con al menos un cambio de `state`: **1**
- Frecuencia global de cada código de `state` (consultar su significado en el artículo de
  Scientific Data 2026 del 3W antes de interpretarlos):

|     |    observaciones |
|----:|-----------------:|
|   0 |      2.59453e+07 |
|   1 |      1.86766e+06 |
|   2 |  83107           |
|   3 |  44752           |
|   4 |  40095           |
|   5 |  22214           |
|   6 | 566442           |
|   7 | 225990           |
|   8 |  48291           |
| nan |      4.0284e+06  |

## P5. Variables disponibles (fracción media de datos útiles por instancia)

|             |   disponibilidad |
|:------------|-----------------:|
| T-TPT       |            0.914 |
| P-TPT       |            0.823 |
| P-ANULAR    |            0.816 |
| P-MON-CKP   |            0.645 |
| P-JUS-CKGL  |            0.605 |
| T-JUS-CKP   |            0.502 |
| ABER-CKP    |            0.25  |
| T-PDG       |            0.25  |
| P-PDG       |            0.16  |
| QGL         |            0.131 |
| ABER-CKGL   |            0.045 |
| T-MON-CKP   |            0.013 |
| P-JUS-CKP   |            0.009 |
| P-MON-CKGL  |            0.002 |
| P-MON-SDV-P |            0     |
| PT-P        |            0     |
| QBS         |            0     |
| P-JUS-BS    |            0     |

## Veredicto preliminar (criterios con umbrales explícitos)

| Criterio | Umbral | Cumple |
|---|---|---|
| C1. Instancias con falla y ≥ 2 h de operación normal previa | ≥ 20 | Sí (128) |
| C2. De ellas, fallas graduales con ≥ 1 h de transitorio | ≥ 10 | Sí (66) |
| C3. Secuencias de ≥ 24 h (varias actualizaciones del modelo) | ≥ 10 | Sí (95) |
| C4. Variables con ≥ 90 % de datos útiles | ≥ 6 | No (1) |
| C5. Instancias normales con cambios de estado operativo | ≥ 10 | No (1) |

Cadenas en que una instancia normal precede a una de falla (mismo pozo): 3 (con falla gradual: 0).

Nota: C4 es un promedio global; la disponibilidad varía por pozo (revisa `disponibilidad_variables.csv` y filtra pozos antes de modelar).

**3W no alcanza como caso real principal** con estos umbrales; revisar los criterios que fallan, filtrar pozos con buenas variables y considerar PRONTO.