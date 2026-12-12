# -*- coding: utf-8 -*-
"""
cv_postproc.py
==============
Post-procesamiento del módulo de VISIÓN COMPUTACIONAL (§5.4.4 del informe).

Toma las detecciones de YOLOv8 sobre un frame y produce un CVDetection con:
    - hay_polvo        : ¿se detectó polvo?
    - area_relativa    : fracción del frame cubierta por polvo (0.0-1.0)
    - n_boxes          : número de detecciones
    - confianza_max    : confianza máxima
    - inference_ms     : latencia de inferencia (se mide afuera y se pasa aquí)

Punto clave — el ÁREA RELATIVA se calcula por UNIÓN de las cajas, no por suma:
una nube de polvo suele partirse en varias cajas solapadas; sumar sus áreas
sobrecontaría y podría superar 1.0. Se rasteriza la unión en una grilla y se mide
la fracción cubierta. Esto se conecta directo con el "área visual de polvo" que el
integrador usa para los umbrales de alerta (§5.5.3).

El núcleo depende solo de numpy y se prueba con cajas sintéticas (ver auto-test).
El adaptador `from_ultralytics()` extrae las cajas de un objeto Results de
Ultralytics (eso sí requiere que tengas el modelo corriendo).

Requisitos del núcleo: numpy.
"""
import time
import numpy as np

from contracts import CVDetection

# Umbral de confianza por defecto (fuente única de verdad). Elegido en VALIDACIÓN
# para el modelo final (polvo_yolov8n_A) como el punto de especificidad 0,95 por
# frame; en test da recall 0,815 y especificidad 0,942 (REVIEW_ARQUITECTURA.md, C1).
# Si se cambia el modelo, este umbral se vuelve a elegir en validación.
CONF_POR_DEFECTO = 0.08


def area_union(boxes, frame_w, frame_h, escala=0.25):
    """
    Fracción del frame cubierta por la UNIÓN de las cajas (evita doble conteo).

    boxes  : lista de (x1, y1, x2, y2) en píxeles.
    escala : factor de submuestreo de la grilla (0.25 = grilla a 1/4 de resolución,
             ~16x más rápido, error despreciable para nubes grandes). Usa 1.0 para
             cálculo exacto.
    """
    if not boxes:
        return 0.0
    gw = max(1, int(round(frame_w * escala)))
    gh = max(1, int(round(frame_h * escala)))
    mask = np.zeros((gh, gw), dtype=bool)
    for (x1, y1, x2, y2) in boxes:
        xs1 = int(np.clip(round(min(x1, x2) * escala), 0, gw))
        xs2 = int(np.clip(round(max(x1, x2) * escala), 0, gw))
        ys1 = int(np.clip(round(min(y1, y2) * escala), 0, gh))
        ys2 = int(np.clip(round(max(y1, y2) * escala), 0, gh))
        if xs2 > xs1 and ys2 > ys1:
            mask[ys1:ys2, xs1:xs2] = True
    return float(mask.mean())


def postprocess(boxes, confidences, frame_w, frame_h,
                conf_thresh=CONF_POR_DEFECTO, area_thresh=0.0, inference_ms=0.0,
                ts=None, escala=0.25):
    """
    Convierte cajas + confianzas en un CVDetection.

    boxes        : lista de (x1,y1,x2,y2) en píxeles.
    confidences  : lista de confianzas (mismo orden que boxes).
    conf_thresh  : umbral de confianza para contar una detección.
    area_thresh  : área mínima para declarar hay_polvo (0 = cualquier detección).
    """
    pares = [(b, c) for b, c in zip(boxes, confidences) if c >= conf_thresh]
    boxes_f = [b for b, _ in pares]
    confs_f = [c for _, c in pares]

    area = area_union(boxes_f, frame_w, frame_h, escala) if boxes_f else 0.0
    n = len(boxes_f)
    conf_max = max(confs_f) if confs_f else 0.0
    hay = (n > 0) and (area > area_thresh)

    return CVDetection(
        ts=ts if ts is not None else time.time(),
        hay_polvo=hay,
        area_relativa=area,
        n_boxes=n,
        confianza_max=float(conf_max),
        inference_ms=float(inference_ms),
    )


def from_ultralytics(result, inference_ms=0.0, conf_thresh=CONF_POR_DEFECTO, **kw):
    """
    Adaptador: extrae cajas y confianzas de un objeto Results de Ultralytics
    (una imagen) y produce un CVDetection.

    Uso en la Pi:
        from ultralytics import YOLO
        model = YOLO("best.ncnn")           # o best.pt / best.onnx
        res = model(frame, verbose=False)[0]
        det = from_ultralytics(res, inference_ms=res.speed["inference"])
    """
    h, w = result.orig_shape
    b = getattr(result, "boxes", None)
    if b is None or len(b) == 0:
        return postprocess([], [], w, h, conf_thresh=conf_thresh,
                           inference_ms=inference_ms, **kw)
    xyxy = b.xyxy.cpu().numpy()          # (N, 4) en píxeles
    confs = b.conf.cpu().numpy()         # (N,)
    boxes = [tuple(float(v) for v in row) for row in xyxy]
    return postprocess(boxes, [float(c) for c in confs], w, h,
                       conf_thresh=conf_thresh, inference_ms=inference_ms, **kw)


# --------------------------------------------------------------------------
# Detectores: misma interfaz `detectar(frame_bgr, conf, ts) -> CVDetection`.
# --------------------------------------------------------------------------
class DetectorNulo:
    """
    No infiere: siempre "sin polvo". Sirve para validar captura, cadencia y
    almacenamiento (p. ej. el día de la puesta en marcha) antes de cargar el modelo.
    """

    def detectar(self, frame, conf=CONF_POR_DEFECTO, ts=None):
        h, w = frame.shape[:2]
        return postprocess([], [], w, h, conf_thresh=conf, ts=ts)


class DetectorYOLO:
    """YOLOv8 (pesos .pt o export NCNN) vía Ultralytics."""

    def __init__(self, modelo, imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(modelo)
        self.imgsz = imgsz

    def detectar(self, frame, conf=CONF_POR_DEFECTO, ts=None):
        res = self.model(frame, imgsz=self.imgsz, conf=conf, verbose=False)[0]
        ms = float(getattr(res, "speed", {}).get("inference", 0.0))
        return from_ultralytics(res, inference_ms=ms, conf_thresh=conf, ts=ts)


def crear_detector(modelo, imgsz=640):
    """`modelo="nulo"` -> DetectorNulo; cualquier otra cosa -> ruta a los pesos YOLO."""
    if modelo in (None, "nulo"):
        return DetectorNulo()
    return DetectorYOLO(modelo, imgsz)


# --------------------------------------------------------------------------
# Auto-test: valida el cálculo de área (unión) con cajas sintéticas.
# --------------------------------------------------------------------------
def _autotest():
    print(">> Auto-test del post-procesamiento CV (sin modelo)\n")

    # 1) Dos cajas SOLAPADAS en un frame 100x100 -> área por unión, no por suma.
    #    A=(0,0,60,60)=0.36  B=(40,40,100,100)=0.36  solape=(40,40,60,60)=0.04
    #    Unión = 0.36 + 0.36 - 0.04 = 0.68
    boxes = [(0, 0, 60, 60), (40, 40, 100, 100)]
    confs = [0.9, 0.8]
    det = postprocess(boxes, confs, 100, 100, escala=1.0, inference_ms=85.0)
    assert abs(det.area_relativa - 0.68) < 1e-6, f"área unión mal: {det.area_relativa}"
    assert det.n_boxes == 2 and det.hay_polvo
    assert abs(det.confianza_max - 0.9) < 1e-9
    print(f"   [OK] unión de 2 cajas solapadas: área={det.area_relativa:.3f} "
          f"(suma ingenua daría 0.72) n_boxes={det.n_boxes} conf_max={det.confianza_max}")

    # 2) Filtro por confianza: una caja bajo el umbral se descarta.
    det2 = postprocess([(0, 0, 50, 50), (0, 0, 90, 90)], [0.9, 0.10],
                       100, 100, conf_thresh=0.25, escala=1.0)
    assert det2.n_boxes == 1, "no filtró por confianza"
    assert abs(det2.area_relativa - 0.25) < 1e-6, "área tras filtro incorrecta"
    print(f"   [OK] filtro por confianza: n_boxes={det2.n_boxes} "
          f"área={det2.area_relativa:.3f} (la caja de conf 0.10 se descartó)")

    # 3) Frame sin polvo -> hay_polvo False, área 0.
    det3 = postprocess([], [], 640, 480)
    assert not det3.hay_polvo and det3.area_relativa == 0.0 and det3.n_boxes == 0
    print("   [OK] frame limpio: hay_polvo=False, área=0.0")

    # 4) La grilla submuestreada (escala 0.25) aproxima bien el área exacta.
    big = [(50, 50, 550, 400)]
    exact = postprocess(big, [0.9], 640, 480, escala=1.0).area_relativa
    approx = postprocess(big, [0.9], 640, 480, escala=0.25).area_relativa
    assert abs(exact - approx) < 0.02, f"submuestreo impreciso: {exact} vs {approx}"
    print(f"   [OK] submuestreo (0.25) vs exacto: {approx:.3f} vs {exact:.3f} "
          "(diferencia < 2%)\n")

    print(">> Todos los tests pasaron. Listo para conectar al modelo YOLOv8 (best.pt/NCNN).")


if __name__ == "__main__":
    _autotest()
