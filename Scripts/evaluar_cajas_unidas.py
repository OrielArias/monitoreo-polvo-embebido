# -*- coding: utf-8 -*-
"""
evaluar_cajas_unidas.py
=======================
Compara en VALIDACIÓN el modelo A con el experimento "cajas unidas" (A_unidas:
mismo modelo, split e hiperparámetros; solo cambian las etiquetas a una caja
envolvente por frame). No usa el test.

Métricas:
  - por frame (puntuación = confianza máxima del frame): AUC y recall a
    especificidad 0,95, con bootstrap pareado (2.000 réplicas, mismas imágenes);
  - por caja: AP50 frente a las cajas originales y frente a las cajas unidas
    (método de Ultralytics, funciones de analisis_map_iou.py).

Uso (desde Scripts/):
    python evaluar_cajas_unidas.py
"""
import os
import json
import numpy as np
from sklearn.metrics import roc_auc_score

import analisis_map_iou as am

AQUI = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(AQUI, "..", "CV")
MODELOS = {
    "A": (os.path.join(CV, "Agrupados", "A", "best.pt"),
          os.path.join(CV, "modelo_final", "preds_val_conf0001.json")),
    "A_unidas": (os.path.join(CV, "Agrupados", "A_unidas", "best.pt"),
                 os.path.join(CV, "Agrupados", "A_unidas", "preds_val_conf0001.json")),
}
UNIDAS = os.path.join(AQUI, "dataset_yolo_unidas")
N_BOOT, SEMILLA, ESP = 2000, 0, 0.95


def predecir(modelo, imgs, cache):
    am.MODELO = modelo                    # analisis_map_iou.predecir usa esta ruta
    return am.predecir(imgs, cache)


def recall_a_especificidad(y, s, esp=ESP):
    """Umbral = menor puntuación con la que la especificidad llega a `esp`
    (frame positivo si s >= umbral); devuelve el recall con ese umbral."""
    neg = np.sort(s[y == 0])
    k = int(np.ceil(esp * len(neg)))      # al menos k negativos bajo el umbral
    umbral = np.nextafter(neg[k - 1], np.inf)
    return float(np.mean(s[y == 1] >= umbral)), float(umbral)


def main():
    imgs = am.leer_lista("val")
    y = np.array([len(am.leer_gt(p)) > 0 for p in imgs], dtype=int)
    gt_orig = [am.leer_gt(p) for p in imgs]
    gt_unid = []
    for p in imgs:
        rel = os.path.relpath(p, am.DATA)
        gt_unid.append(am.leer_gt(os.path.join(UNIDAS, rel)))

    res, scores = {}, {}
    for nombre, (modelo, cache) in MODELOS.items():
        preds = predecir(modelo, imgs, cache)
        s = np.array([c.max() if len(c) else 0.0 for _, c in preds])
        scores[nombre] = s
        rec, umb = recall_a_especificidad(y, s)
        res[nombre] = dict(
            auc_frame=roc_auc_score(y, s),
            recall_esp095=rec, umbral_esp095=umb,
            ap50_cajas_originales=am.ap_dataset(gt_orig, preds, 0.5),
            ap50_cajas_unidas=am.ap_dataset(gt_unid, preds, 0.5),
        )
        print(nombre, {k: round(v, 4) for k, v in res[nombre].items()})

    rng = np.random.default_rng(SEMILLA)
    d_auc, d_rec = [], []
    a, u = scores["A"], scores["A_unidas"]
    n = len(y)
    while len(d_auc) < N_BOOT:
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        d_auc.append(roc_auc_score(y[i], u[i]) - roc_auc_score(y[i], a[i]))
        d_rec.append(recall_a_especificidad(y[i], u[i])[0]
                     - recall_a_especificidad(y[i], a[i])[0])
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res["diferencia_unidas_menos_A"] = dict(
        auc=res["A_unidas"]["auc_frame"] - res["A"]["auc_frame"], auc_ic95=ic(d_auc),
        recall=res["A_unidas"]["recall_esp095"] - res["A"]["recall_esp095"], recall_ic95=ic(d_rec),
    )
    print("A_unidas - A:", res["diferencia_unidas_menos_A"])

    out = os.path.join(CV, "Agrupados", "A_unidas", "comparacion_val.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("Guardado:", out)


if __name__ == "__main__":
    main()
