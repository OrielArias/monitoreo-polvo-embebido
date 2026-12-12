# Monitoreo de polvo con un sensor óptico y visión computacional en un sistema embebido

Programas del trabajo de título *"Sistema embebido de bajo costo con sensores ópticos y visión
computacional para el monitoreo de material particulado en faenas mineras"* (Departamento de
Ingeniería Eléctrica, Universidad de Chile, 2026).

El sistema corre en una Raspberry Pi 4 y registra en paralelo un sensor de material particulado
(Plantower PMS5003T), una sonda de temperatura y humedad (Sensirion SHT45) y una cámara (OV5647)
cuyas imágenes procesa un detector de polvo YOLOv8n en formato NCNN. Ambas vías se sincronizan y
se guardan en una base de datos SQLite.

## Flujo de datos

```
datos públicos (URDE) -> preparar -> entrenar -> evaluar (prueba usada una vez) -> exportar a NCNN
      -> sistema embebido en la Raspberry Pi -> SQLite -> análisis de los ensayos (E0, E1, E6)
```

## Programas (`Scripts/`)

### Sistema embebido (Raspberry Pi)

| Programa | Función |
|---|---|
| `contracts.py` | Estructuras de datos compartidas entre los procesos |
| `almacenamiento.py` | Esquema SQLite (modo WAL), corridas y escritura por lotes |
| `lcs_reader.py` | Lectura de la trama serial del PMS5003/PMS5003T |
| `sht_reader.py` | Lectura I2C de la sonda SHT4x/SHT3x con verificación CRC |
| `fuentes_video.py` | Fuentes de imágenes intercambiables (CSI, USB, video, carpeta) |
| `cv_postproc.py` | Detector y área de polvo por unión de cajas |
| `calibrator.py` | Calibración en línea y corrección por humedad (κ-Köhler) |
| `esqueleto_integracion.py` | Programa principal: procesos, colas, sincronización y alertas |

### Datos y modelo de visión computacional (PC o Google Colab)

| Programa | Función |
|---|---|
| `urde_mask_to_bbox.py` | Máscaras de URDE a cajas en formato YOLO |
| `split_agrupado_urde.py` | Partición entrenamiento/validación/prueba agrupada por secuencia (sin fuga) |
| `unir_cajas_dataset.py` | Variante con una caja por frame |
| `crear_dataset_seg.py` | Variante en formato de segmentación |
| `entrenamiento_YOLOv8n.ipynb` | Entrenamiento en Google Colab (sin salidas) |
| `evaluar_modelo_cv.py` | Evaluación en validación o prueba |
| `eval_fuga_cv.py` | Efecto de la fuga de datos entre conjuntos |
| `analisis_map_iou.py` | Emparejamiento de cajas y mAP |
| `evaluar_cajas_unidas.py`, `evaluar_seg.py` | Comparación de variantes con el modelo base |
| `analisis_errores_cv.py` | Errores del modelo según el tamaño del polvo |

### Análisis

| Programa | Función |
|---|---|
| `analisis_dustreadings.py` | Correlación entre área de polvo y PM10 de referencia (DustReadings) |
| `validacion_cruzada_th.py` | E0: temperatura y humedad PMS5003T vs SHT45 (Bland–Altman) |
| `analisis_e1.py` | E1: visibilidad del polvo por nivel |
| `analisis_e6.py` | E6: detección por frame, retardo entre sensores y alarma conjunta |

Los análisis de los ensayos traen una verificación con datos sintéticos:
`python analisis_e6.py --autotest`.

## Uso rápido

```bash
pip install -r requirements.txt
cd Scripts
python esqueleto_integracion.py --modo sim --segundos 30      # sistema completo simulado
```

En la Raspberry Pi, con los sensores conectados:

```bash
python esqueleto_integracion.py --modo real --puerto /dev/serial0 --fuente picam \
    --modelo <carpeta_modelo_ncnn> --fps 2 --segundos 300 --meta ensayo=E0 --eventos
```

## Datos y modelos

No se incluyen los conjuntos de datos, los pesos de los modelos ni las bases de datos de los
ensayos. URDE y DustReadings son públicos (de Silva et al., 2023). Varios programas esperan una
carpeta `CV/` junto a `Scripts/` con los modelos y resultados, y el conjunto en
`Scripts/dataset_yolo/`; las rutas se pueden cambiar con sus argumentos de línea de comandos.
