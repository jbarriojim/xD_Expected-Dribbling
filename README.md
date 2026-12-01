# xD - Expected-Dribbling
A probabilistic model to evaluate dribbling success in football/soccer using event and tracking data.
Modelo probabilístico para evaluar el éxito de regates en fútbol.

**Expected Dribbling (xD)** is an advanced analytics model that calculates the probability of a successful dribble in football, considering multiple contextual factors including spatial positioning, defensive pressure, player velocity, and match context.
**Expected Dribbling (xD)** es un modelo de analítica avanzada que calcula la probabilidad de éxito de un regate en fútbol, considerando múltiples factores contextuales incluyendo posición espacial, presión defensiva, velocidad del jugador y contexto del partido.

This repository contains implementations in both Python and R, making it accessible to the broader sports analytics community.
Este repositorio contiene implementaciones tanto en Python como en R, haciéndolo accesible para toda la comunidad de analítica deportiva.

# Key Features / Características Principales

- Multi-factor Analysis / Análisis Multifactorial:
Incorporates field position, velocity, defensive pressure, teammate support, and match context
- Dual Implementation / Implementación Dual:
Available in both Python and R with identical functionality
- Event Data Compatible / Compatible con Datos de Eventos: 
Works with standard football event data formats (Opta, StatsBomb, etc.)
- Extensible Framework / Framework Extensible: 
Designed to incorporate additional features like tracking data
- Performance Metrics / Métricas de Rendimiento: 
Evaluate both offensive (xD)

# Model Components
The xD model evaluates three main components:

Attack Component (A): Field position, velocity, teammate support, movement direction
Defense Component (D): Defensive pressure, coverage, physical mismatch
Context Component (X): Match time, score differential

Final calculation: xD = A × (1 - D) × X

# xD v2 · Revisión con más datos (noviembre 2026)

Desde el TFM (junio 2025) el modelo se ha revisado con la misma fuente, Hudl StatsBomb Open Data, pero a mucha más escala: **138.745 regates**, de los que 14.608 tienen frame 360. La zona del campo y los pesos, que en el TFM se fijaban a mano, ahora se estiman con los datos.
`xDCalculator.py` y `xDCalculator.R` **no se han tocado**: reproducen exactamente los resultados del TFM (v1).

## Hallazgos

1. **Los frames 360 de los regates fallidos vienen girados 180°.** StatsBomb publica el freeze frame de los regates fallidos con el campo invertido respecto al evento. De 4.412 frames girados, solo 1 corresponde a un regate exitoso, mientras que el 90 % de los que vienen bien orientados sí lo son. El TFM usaba el frame sin corregir, así que en los regates fallidos el regateador aparecía en el lado contrario del campo. El pipeline nuevo los gira.
2. **Z_campo iba al revés que los datos.** El éxito real **baja** hacia la portería rival y en las bandas del último tercio (32–45 %), y **sube** en campo propio y por el centro (65–76 %). La correlación de Spearman entre la fórmula original y el mapa observado es −0,61. Z_campo pasa a ser una matriz empírica de 18×9 zonas (`model/zcampo_18x9.csv`).
3. **Evaluación** sobre 7.510 regates masculinos con 360. Z_campo se construye con 67.062 regates de otros partidos. La AUC mide si el modelo ordena bien los regates (0,5 = azar); el Brier mide el error de la probabilidad (predecir siempre la media da 0,247).

| Versión | AUC | Brier | xD medio (éxito real 55,6 %) |
|---|---|---|---|
| v1 TFM con frames sin girar | 0,739* | 0,432 | 10,2 % |
| v1 TFM con frames bien orientados | 0,465 | 0,438 | 13,2 % |
| v1.1 fórmula corregida | 0,607 | 0,447 | 10,4 % |
| **v2 calibrada** (validación cruzada por competición) | **0,619** | **0,237** | 55,7 % |

\* Es espurio: el frame girado delata que el regate falló.

**v2 es la versión de referencia.** Mantiene los componentes del TFM (zona, velocidad, ángulo, compañeros, presión, cobertura, marcador, minuto y fatiga), pero con los pesos estimados a partir de los datos mediante una regresión logística. Su xD es una probabilidad calibrada: de los regates con xD = 40 %, sale bien un 40 %. La **dificultad** es 1 − xD. Lo que más pesa, por este orden: la zona del campo, la distancia al defensor más cercano y los defensores a menos de 2 m. Velocidad, marcador, minuto y fatiga apenas aportan.

**RoE (Regates sobre lo Esperado) = regates completados − xD acumulado**, el equivalente a G − xG para el regate. `pipeline/player_tables.py` genera las tablas por competición.

**Cautelas.** Una AUC de 0,62 es un poder discriminante modesto, aunque razonable para predecir un regate con solo eventos y un frame. La distancia al defensor podría estar algo inflada si los frames de los regates fallidos se capturan en otro momento del duelo, igual que se publican girados.

## Estructura

| Ruta | Contenido |
|---|---|
| `xDCalculator.py`, `xDCalculator.R` | v1, el código original del TFM (sin cambios) |
| `xd/` | paquete Python: `formula.py` (v1 réplica y v1.1), `v2.py`, `features.py` (frame 360 → variables en metros), `zones.py` |
| `R/xd.R` | port de v1.1 y v2 a R, con alineación de frames (da los mismos resultados que Python) |
| `model/` | `zcampo_18x9.csv` + `xd_v2.json`, los parámetros del modelo, compartidos por Python y R |
| `pipeline/` | descarga y extracción, mapa de calor, evaluación, tablas de jugadores |

## Reproducir

```bash
pip install -r requirements.txt
python pipeline/build_dribbles.py --competitions all --suffix _all       # descarga ~1,4 GB con caché en data/raw
python pipeline/heatmap_zcampo.py --suffix _all --gender male --desde 2015
python pipeline/evaluate_models.py                                       # ajusta v2 y exporta model/
python pipeline/player_tables.py --competition "FIFA World Cup" --season 2022
```

Uso en R:
```r
source("R/xd.R")
modelo <- xd_load_model("model")
f <- xd_frame_features(freeze_frame, event_x = 102, event_y = 24)   # gira el frame si viene invertido
xd_v2(modelo, x = f$x, y = f$y, velocity = 22, angle = 15, features = f, minute = 77)
```

Datos: [Hudl StatsBomb Open Data](https://github.com/statsbomb/open-data).
