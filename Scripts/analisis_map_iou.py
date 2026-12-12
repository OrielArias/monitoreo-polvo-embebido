# -*- coding: utf-8 -*-
"""
analisis_map_iou.py
===================
Análisis DESCRIPTIVO de por qué el mAP50 del modelo final es bajo (0,091 en test)
mientras la detección por frame es buena (AUC 0,962). No entrena ni elige nada:
usa el modelo final y el umbral ya fijados, así que no "gasta" el test.

Preguntas:
  1. ¿Cuánto sube el AP al relajar la superposición exigida (IoU 0,10 / 0,25 / 0,30 / 0,50)?
  2. ¿Cuánto sube si se comparan cajas UNIDAS por frame (una caja que encierra todo
     el polvo real vs una que encierra todo el polvo predicho)?
  3. ¿Cuántas cajas reales vs predichas hay por frame (fragmentación)?
  4. En los frames con polvo que el modelo SÍ detecta, ¿qué IoU logra la mejor caja?

Método de AP: el mismo de Ultralytics (emparejamiento greedy por IoU, curva P-R con
envolvente e integración en 101 puntos). Se valida reproduciendo el mAP50 oficial.

Uso:
    python analisis_map_iou.py --split test --confirmo-test
    python analisis_map_iou.py --split val
"""
import os
import json
import argparse
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(AQUI, "..", "CV", "modelo_final", "polvo_yolov8n_A.pt")
DATA = os.path.join(AQUI, "dataset_yolo")
LISTAS = {"test": "agrupado_test.txt", "val": "agrupado_val.txt"}
UMBRAL = 0.08                     # punto de operación fijado en validación
IOUS = [0.10, 0.25, 0.30, 0.50]


# ---------------------------------------------------------------- utilidades
def leer_lista(split):
    with open(os.path.join(DATA, LISTAS[split]), encoding="utf-8") as fh:
        return [os.path.normpath(os.path.join(DATA, l.strip())) for l in fh if l.strip()]


def leer_gt(img):
    partes = img.replace("\\", "/").rsplit("/images/", 1)
    lab = os.path.splitext(partes[0] + "/labels/" + partes[1])[0] + ".txt"
    cajas = []
    if os.path.exists(lab):
        with open(lab) as fh:
            for l in fh:
                v = l.split()
                if len(v) == 5:
                    cx, cy, w, h = map(float, v[1:])
                    cajas.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(cajas, dtype=float).reshape(-1, 4)


def iou_matriz(a, b):
    """IoU entre cajas xyxy (normalizadas). a: (n,4), b: (m,4) -> (n,m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def unir(cajas):
    """Caja que encierra todas las cajas dadas."""
    return np.array([[cajas[:, 0].min(), cajas[:, 1].min(),
                      cajas[:, 2].max(), cajas[:, 3].max()]])


def emparejar(gt, pred, conf, umbral_iou):
    """Réplica exacta de Ultralytics (DetectionValidator.match_predictions):
    1) pares (GT, pred) con IoU >= umbral, ordenados por IoU descendente;
    2) cada predicción conserva su par de mayor IoU; np.unique deja el arreglo
       ordenado por índice de predicción;
    3) cada GT se queda con la primera predicción en ese orden. Como Ultralytics entrega
       las predicciones ordenadas por confianza descendente, en la práctica cada GT se
       asigna a la predicción DE MAYOR CONFIANZA que lo supera en IoU.
    Devuelve tp en el orden original de `pred`."""
    tp = np.zeros(len(pred), dtype=bool)
    if len(gt) == 0 or len(pred) == 0:
        return tp
    o = np.argsort(-conf, kind="stable")          # garantiza el orden de Ultralytics
    m = iou_matriz(gt, pred[o])
    matches = np.array(np.nonzero(m >= umbral_iou)).T
    if matches.shape[0]:
        if matches.shape[0] > 1:
            matches = matches[m[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        tp[o[matches[:, 1]]] = True
    return tp


def ap_101(tp, conf, n_gt):
    """AP con envolvente e integración en 101 puntos (Ultralytics / COCO)."""
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    o = np.argsort(-conf, kind="stable")
    tpc = np.cumsum(tp[o])
    fpc = np.cumsum(~tp[o])
    rec = tpc / n_gt
    pre = tpc / (tpc + fpc)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], pre, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def ap_dataset(gts, preds, umbral_iou):
    tps, confs, n_gt = [], [], 0
    for g, (cajas, conf) in zip(gts, preds):
        n_gt += len(g)
        tps.append(emparejar(g, cajas, conf, umbral_iou))
        confs.append(conf)
    return ap_101(np.concatenate(tps), np.concatenate(confs), n_gt)


# ---------------------------------------------------------------- inferencia
def predecir(imgs, cache):
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            d = json.load(fh)
        if [x["img"] for x in d] == [os.path.basename(p) for p in imgs]:
            print(f">> Predicciones leídas de {cache}")
            return [(np.array(x["xyxyn"]).reshape(-1, 4), np.array(x["conf"])) for x in d]
    from ultralytics import YOLO
    model = YOLO(MODELO)
    salida, d = [], []
    for k, p in enumerate(imgs):
        # Mismos parámetros que la validación de Ultralytics (conf 0,001, NMS 0,7).
        r = model.predict(p, conf=0.001, iou=0.7, imgsz=640, max_det=300,
                          device="cpu", verbose=False)[0]
        xy = r.boxes.xyxyn.numpy().astype(float)
        cf = r.boxes.conf.numpy().astype(float)
        salida.append((xy, cf))
        d.append(dict(img=os.path.basename(p), xyxyn=xy.tolist(), conf=cf.tolist()))
        if (k + 1) % 100 == 0:
            print(f"   {k + 1}/{len(imgs)}")
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    return salida


# ---------------------------------------------------------------- análisis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--confirmo-test", action="store_true")
    ap.add_argument("--salida", default=os.path.join(AQUI, "..", "CV", "modelo_final"))
    args = ap.parse_args()
    if args.split == "test" and not args.confirmo_test:
        raise SystemExit("Análisis descriptivo del test con el modelo y umbral ya fijados. "
                         "Agrega --confirmo-test.")

    imgs = leer_lista(args.split)
    gts = [leer_gt(p) for p in imgs]
    preds = predecir(imgs, os.path.join(args.salida, f"preds_{args.split}_conf0001.json"))
    pos = [len(g) > 0 for g in gts]
    res = dict(split=args.split, n=len(imgs), con_polvo=int(sum(pos)), umbral=UMBRAL)

    # 1. AP por caja a distintos IoU
    res["ap_cajas"] = {f"{t:.2f}": ap_dataset(gts, preds, t) for t in IOUS}

    # 2. AP con cajas unidas por frame (GT: unión de cajas reales; predicción: unión de
    #    las cajas con conf >= UMBRAL, puntaje = conf máxima).
    gts_u, preds_u = [], []
    for g, (c, cf) in zip(gts, preds):
        gts_u.append(unir(g) if len(g) else np.zeros((0, 4)))
        sel = cf >= UMBRAL
        if sel.any():
            preds_u.append((unir(c[sel]), np.array([cf.max()])))
        else:
            preds_u.append((np.zeros((0, 4)), np.zeros(0)))
    res["ap_unidas"] = {f"{t:.2f}": ap_dataset(gts_u, preds_u, t) for t in IOUS}

    # Línea base trivial: en cada frame detectado, predecir el FRAME COMPLETO. Si el AP
    # unido del modelo no la supera, ese umbral de IoU no mide localización.
    base = [(np.array([[0.0, 0.0, 1.0, 1.0]]), pu[1]) if len(pu[1]) else pu for pu in preds_u]
    res["ap_unidas_linea_base_frame_completo"] = {
        f"{t:.2f}": ap_dataset(gts_u, base, t) for t in IOUS}

    # 3. Fragmentación: cajas por frame con polvo (predicción con conf >= UMBRAL)
    n_gt = np.array([len(g) for g, p in zip(gts, pos) if p])
    n_pr = np.array([int((cf >= UMBRAL).sum()) for (c, cf), p in zip(preds, pos) if p])
    res["cajas_por_frame_con_polvo"] = dict(
        gt_media=float(n_gt.mean()), gt_mediana=float(np.median(n_gt)), gt_max=int(n_gt.max()),
        gt_frac_mas_de_1=float((n_gt > 1).mean()),
        pred_media=float(n_pr.mean()), pred_mediana=float(np.median(n_pr)),
        pred_frac_mas_de_1=float((n_pr > 1).mean()))

    # 4. En los frames con polvo detectados (TP por frame), mejor IoU caja a caja y
    #    IoU entre cajas unidas.
    mejor, unida, area_gt = [], [], []
    for g, (c, cf), p in zip(gts, preds, pos):
        sel = cf >= UMBRAL
        if not p or not sel.any():
            continue
        mejor.append(iou_matriz(g, c[sel]).max())
        unida.append(iou_matriz(unir(g), unir(c[sel]))[0, 0])
        ug = unir(g)[0]
        area_gt.append((ug[2] - ug[0]) * (ug[3] - ug[1]))
    mejor, unida = np.array(mejor), np.array(unida)

    def resumen(v):
        return dict(n=len(v), mediana=float(np.median(v)), media=float(v.mean()),
                    frac_ge_050=float((v >= 0.5).mean()), frac_ge_030=float((v >= 0.3).mean()),
                    frac_ge_010=float((v >= 0.1).mean()), frac_cero=float((v == 0).mean()))
    res["tp_frame_mejor_iou_caja"] = resumen(mejor)
    res["tp_frame_iou_unidas"] = resumen(unida)
    res["tp_frame_area_gt_unida_mediana"] = float(np.median(area_gt))

    # Imprimir
    print(f"\n== {args.split}: {res['n']} imágenes, {res['con_polvo']} con polvo ==")
    print("AP por caja (método Ultralytics):")
    for k, v in res["ap_cajas"].items():
        print(f"   IoU {k}: {v:.3f}")
    print("AP con cajas unidas por frame (entre paréntesis: línea base frame completo):")
    for k, v in res["ap_unidas"].items():
        print(f"   IoU {k}: {v:.3f}  ({res['ap_unidas_linea_base_frame_completo'][k]:.3f})")
    f = res["cajas_por_frame_con_polvo"]
    print(f"Cajas por frame con polvo: reales media {f['gt_media']:.2f} (mediana "
          f"{f['gt_mediana']:.0f}, máx {f['gt_max']}, {f['gt_frac_mas_de_1']:.0%} con >1) | "
          f"predichas media {f['pred_media']:.2f} ({f['pred_frac_mas_de_1']:.0%} con >1)")
    for nombre in ("tp_frame_mejor_iou_caja", "tp_frame_iou_unidas"):
        r = res[nombre]
        print(f"{nombre}: n={r['n']} mediana={r['mediana']:.2f} "
              f"≥0,5: {r['frac_ge_050']:.0%}  ≥0,3: {r['frac_ge_030']:.0%}  "
              f"≥0,1: {r['frac_ge_010']:.0%}  =0: {r['frac_cero']:.0%}")
    print(f"Área mediana de la caja real unida (fracción del frame): "
          f"{res['tp_frame_area_gt_unida_mediana']:.3f}")

    out = os.path.join(args.salida, f"analisis_map_iou_{args.split}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"\n>> {out}")


if __name__ == "__main__":
    main()
