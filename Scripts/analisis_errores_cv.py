# -*- coding: utf-8 -*-
"""
analisis_errores_cv.py
======================
¿Dónde falla el modelo A? Análisis DESCRIPTIVO en VALIDACIÓN (no usa el test, no
entrena ni elige nada), con el punto de operación ya fijado (especificidad 0,95).

Frames CON polvo (aciertos vs falsos negativos), según la máscara real de URDE:
  - área de polvo (% del frame);
  - contraste local: |luminancia media del polvo − luminancia de un anillo de 15 px
    alrededor|, en niveles de gris 0–255 (proxy de "polvo tenue").
Frames SIN polvo (verdaderos negativos vs falsos positivos):
  - origen (aleatorio / secuencial);
  - en los secuenciales, distancia (en frames) al frame con polvo más cercano de la
    secuencia completa de URDE (¿los FP están en el borde de un evento?).

Uso (desde Scripts/):  python analisis_errores_cv.py
Salida: CV/modelo_final/analisis_errores_val.json
"""
import os
import csv
import json
import numpy as np
import cv2

import analisis_map_iou as am
from crear_dataset_seg import ruta_mascara, UMBRAL, KERNEL, MIN_AREA
from evaluar_cajas_unidas import recall_a_especificidad

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(AQUI, "..", "CV", "modelo_final", "analisis_errores_val.json")
SEQ_MASKS = os.path.join(AQUI, "..", "URDEdataset_r2", "URDEdataset_r2",
                         "SequentialDataset_7k", "Segmentation_masks")
ANILLO = 15


def binarizar(mask):
    _, bw = cv2.threshold(mask, UMBRAL, 255, cv2.THRESH_BINARY)
    k = np.ones((KERNEL, KERNEL), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)


def area_y_contraste(img_path, nombre):
    bw = binarizar(cv2.imread(ruta_mascara(nombre), cv2.IMREAD_GRAYSCALE)) > 0
    gris = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gris.shape != bw.shape:
        gris = cv2.resize(gris, bw.shape[::-1])
    anillo = cv2.dilate(bw.astype(np.uint8), np.ones((2 * ANILLO + 1,) * 2, np.uint8)) > 0
    anillo &= ~bw
    c = abs(float(gris[bw].mean()) - float(gris[anillo].mean())) if anillo.any() else float("nan")
    return 100.0 * bw.mean(), c


def polvo_en_secuencia():
    """Índices de la secuencia completa (7311 frames) con polvo según la máscara."""
    con = []
    for f in os.listdir(SEQ_MASKS):
        m = cv2.imread(os.path.join(SEQ_MASKS, f), cv2.IMREAD_GRAYSCALE)
        bw = binarizar(m)
        n, _, st, _ = cv2.connectedComponentsWithStats(bw)
        if n > 1 and st[1:, cv2.CC_STAT_AREA].max() >= MIN_AREA * bw.size:
            con.append(int(os.path.splitext(f)[0]))
    return np.array(sorted(con))


def resumen(v):
    v = np.asarray([x for x in v if x == x], float)
    if len(v) == 0:
        return None
    return dict(n=len(v), mediana=float(np.median(v)),
                p25=float(np.percentile(v, 25)), p75=float(np.percentile(v, 75)))


def por_tercil(valor, acierto):
    """Recall por tercil de `valor` (terciles calculados sobre todos los positivos)."""
    valor, acierto = np.asarray(valor, float), np.asarray(acierto, bool)
    cortes = np.percentile(valor, [100 / 3, 200 / 3])
    grupo = np.digitize(valor, cortes)
    out = []
    for g, nom in enumerate(("bajo", "medio", "alto")):
        s = grupo == g
        out.append(dict(tercil=nom, rango=[float(valor[s].min()), float(valor[s].max())],
                        n=int(s.sum()), recall=float(acierto[s].mean())))
    return out


def main():
    imgs = am.leer_lista("val")
    preds = am.predecir(imgs, os.path.join(AQUI, "..", "CV", "modelo_final",
                                           "preds_val_conf0001.json"))
    y = np.array([len(am.leer_gt(p)) > 0 for p in imgs], dtype=int)
    s = np.array([c.max() if len(c) else 0.0 for _, c in preds])
    rec, umbral = recall_a_especificidad(y, s)
    yhat = s >= umbral
    print(f"Umbral {umbral:.4f}: recall {rec:.3f}")

    origen = {}
    with open(os.path.join(am.DATA, "agrupado_split.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            origen[os.path.basename(r["ruta"])] = r["origen"]

    pos = dict(area=[], contraste=[], acierto=[], nombre=[])
    neg = dict(fp=[], origen=[], dist=[], nombre=[])
    seq_polvo = polvo_en_secuencia()
    for p, yi, hi, si in zip(imgs, y, yhat, s):
        nombre = os.path.basename(p)
        if yi:
            a, c = area_y_contraste(p, nombre)
            pos["area"].append(a); pos["contraste"].append(c)
            pos["acierto"].append(bool(hi)); pos["nombre"].append(nombre)
        else:
            neg["fp"].append(bool(hi)); neg["origen"].append(origen.get(nombre, "?"))
            neg["nombre"].append(nombre)
            if nombre.startswith("seq_"):
                i = int(os.path.splitext(nombre)[0][4:])
                neg["dist"].append(int(np.abs(seq_polvo - i).min()))
            else:
                neg["dist"].append(None)

    ac = np.array(pos["acierto"])
    fp = np.array(neg["fp"])
    dist = neg["dist"]
    res = dict(
        umbral=umbral, matriz=dict(tp=int(ac.sum()), fn=int((~ac).sum()),
                                   fp=int(fp.sum()), tn=int((~fp).sum())),
        positivos=dict(
            area_aciertos=resumen(np.array(pos["area"])[ac]),
            area_fn=resumen(np.array(pos["area"])[~ac]),
            contraste_aciertos=resumen(np.array(pos["contraste"])[ac]),
            contraste_fn=resumen(np.array(pos["contraste"])[~ac]),
            recall_por_tercil_area=por_tercil(pos["area"], ac),
            recall_por_tercil_contraste=por_tercil(pos["contraste"], ac),
            fn=[dict(img=n, area=round(a, 3), contraste=round(c, 1))
                for n, a, c, k in zip(pos["nombre"], pos["area"], pos["contraste"], ac) if not k],
        ),
        negativos=dict(
            fp_por_origen={o: dict(n=int(sum(1 for x in neg["origen"] if x == o)),
                                   fp=int(sum(1 for x, f in zip(neg["origen"], fp) if x == o and f)))
                           for o in sorted(set(neg["origen"]))},
            dist_a_polvo_fp=resumen([d for d, f in zip(dist, fp) if f and d is not None]),
            dist_a_polvo_tn=resumen([d for d, f in zip(dist, fp) if not f and d is not None]),
            fp_a_5_frames_o_menos=int(sum(1 for d, f in zip(dist, fp) if f and d is not None and d <= 5)),
            tn_a_5_frames_o_menos=int(sum(1 for d, f in zip(dist, fp) if not f and d is not None and d <= 5)),
            fp=[dict(img=n, origen=o, dist=d) for n, o, d, f in
                zip(neg["nombre"], neg["origen"], dist, fp) if f],
        ),
    )
    with open(SALIDA, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "negativos"} | {
        "negativos": {k: v for k, v in res["negativos"].items() if k != "fp"}},
        indent=1, ensure_ascii=False)[:4000])
    print("Guardado:", SALIDA)


if __name__ == "__main__":
    main()
