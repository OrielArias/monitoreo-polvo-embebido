# -*- coding: utf-8 -*-
"""
evaluar_seg.py
==============
Evalúa el experimento "segmentación" (A_seg) contra A con los criterios fijados
antes de ver resultados (CV/Agrupados/A_seg/CRITERIOS_DECISION.md). Solo validación
y DustReadings; no usa el test.

1. Principal (OE3): Spearman ρ entre % de área predicha y PM10 en DustReadings,
   imágenes no contaminadas con el entrenamiento A (n = 56). A: unión de cajas a
   su umbral 0,08 (CV/dustreadings/modelo_A/dustreadings.csv). Seg: unión de máscaras
   a su propio umbral de especificidad 0,95 en validación. Bootstrap pareado de Δρ.
2. Secundario (alarma): Δrecall a especificidad 0,95 en validación, bootstrap pareado.

Uso (desde Scripts/):  python evaluar_seg.py
"""
import os
import csv
import json
import numpy as np
import cv2
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import analisis_map_iou as am
from evaluar_cajas_unidas import recall_a_especificidad

AQUI = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(AQUI, "..", "CV")
SEG = os.path.join(CV, "Agrupados", "A_seg", "best.pt")
DR_IMG = os.path.join(AQUI, "..", "URDEdataset_r2", "URDEdataset_r2", "DustReadings", "Max_Dust_Images")
DR_A = os.path.join(CV, "dustreadings", "modelo_A", "dustreadings.csv")
N_BOOT, SEMILLA = 2000, 0


def area_mascaras(r, H, W):
    """% del frame cubierto por la unión de las máscaras predichas."""
    lienzo = np.zeros((H, W), np.uint8)
    if r.masks is not None:
        for poly in r.masks.xyn:
            if len(poly) >= 3:
                pts = (np.asarray(poly) * [W, H]).round().astype(np.int32)
                cv2.fillPoly(lienzo, [pts], 1)
    return 100.0 * lienzo.mean()


def ic(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    from ultralytics import YOLO
    res = {}

    # ---------------- 2. Alarma por frame en validación
    imgs = am.leer_lista("val")
    y = np.array([len(am.leer_gt(p)) > 0 for p in imgs], dtype=int)
    pa = am.predecir(imgs, os.path.join(CV, "modelo_final", "preds_val_conf0001.json"))
    am.MODELO = SEG
    ps = am.predecir(imgs, os.path.join(CV, "Agrupados", "A_seg", "preds_val_conf0001.json"))
    sa = np.array([c.max() if len(c) else 0.0 for _, c in pa])
    ss = np.array([c.max() if len(c) else 0.0 for _, c in ps])
    ra, ua = recall_a_especificidad(y, sa)
    rs, us = recall_a_especificidad(y, ss)
    res["val"] = dict(A=dict(auc=roc_auc_score(y, sa), recall_esp095=ra, umbral=ua),
                      seg=dict(auc=roc_auc_score(y, ss), recall_esp095=rs, umbral=us))
    rng = np.random.default_rng(SEMILLA)
    d_auc, d_rec = [], []
    while len(d_auc) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d_auc.append(roc_auc_score(y[i], ss[i]) - roc_auc_score(y[i], sa[i]))
        d_rec.append(recall_a_especificidad(y[i], ss[i])[0] - recall_a_especificidad(y[i], sa[i])[0])
    res["val"]["delta_auc"] = dict(valor=res["val"]["seg"]["auc"] - res["val"]["A"]["auc"], ic95=ic(d_auc))
    res["val"]["delta_recall"] = dict(valor=rs - ra, ic95=ic(d_rec))

    # ---------------- 1. Área vs PM10 en DustReadings
    with open(DR_A, encoding="utf-8") as fh:
        filas = [r for r in csv.DictReader(fh) if r["contaminada"] == "False"]
    archivo = {os.path.splitext(f)[0].replace(" ", "-"): f for f in os.listdir(DR_IMG)}
    modelo = YOLO(SEG)
    area_a, area_s, area_real, pm10 = [], [], [], []
    for r in filas:
        img = cv2.imread(os.path.join(DR_IMG, archivo[r["imagen"]]))
        H, W = img.shape[:2]
        pr = modelo.predict(img, conf=us, iou=0.7, imgsz=640, device="cpu", verbose=False)[0]
        area_s.append(area_mascaras(pr, H, W))
        area_a.append(float(r["pct_caja_pred"]))
        area_real.append(float(r["pct_pixel_real"]))
        pm10.append(float(r["pm10"]))
    area_a, area_s, area_real, pm10 = map(np.array, (area_a, area_s, area_real, pm10))
    rho_a, p_a = spearmanr(area_a, pm10)
    rho_s, p_s = spearmanr(area_s, pm10)
    rho_r, _ = spearmanr(area_real, pm10)
    d = []
    n = len(pm10)
    while len(d) < N_BOOT:
        i = rng.integers(0, n, n)
        ra_, rs_ = spearmanr(area_a[i], pm10[i])[0], spearmanr(area_s[i], pm10[i])[0]
        if np.isfinite(ra_) and np.isfinite(rs_):
            d.append(rs_ - ra_)
    res["dustreadings"] = dict(
        n=n, rho_A=rho_a, p_A=p_a, rho_seg=rho_s, p_seg=p_s, rho_pixeles_reales=rho_r,
        delta_rho=dict(valor=rho_s - rho_a, ic95=ic(d)),
        rho_seg_vs_area_real=float(spearmanr(area_s, area_real)[0]),
        rho_A_vs_area_real=float(spearmanr(area_a, area_real)[0]),
    )

    c1 = res["dustreadings"]["delta_rho"]["ic95"][0] > 0
    c2 = res["val"]["delta_recall"]["ic95"][0] > -0.10
    res["criterios"] = dict(principal_area=bool(c1), secundario_alarma=bool(c2),
                            llevar_a_la_pi=bool(c1 and c2))
    out = os.path.join(CV, "Agrupados", "A_seg", "evaluacion_seg.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
