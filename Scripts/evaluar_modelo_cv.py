# -*- coding: utf-8 -*-
"""
evaluar_modelo_cv.py
====================
Evalúa uno o más modelos YOLO sobre un split (val o test) de un dataset YOLO,
reportando:
    - métricas de cajas de Ultralytics (P, R, mAP50, mAP50-95), y
    - métricas POR FRAME (¿hay polvo en el frame?) para varios umbrales de
      confianza, con intervalo de confianza de Wilson al 95 %.

Las métricas por frame son las relevantes para la aplicación (alerta de polvo).
El barrido de umbrales en VALIDACIÓN sirve para elegir el punto de operación; el
TEST se evalúa una sola vez, con el modelo y el umbral ya elegidos. Para evitar
usarlo por accidente, `--split test` exige `--confirmo-test`.

Requisitos: ultralytics, numpy.
Uso:
    python evaluar_modelo_cv.py --data dataset_yolo/data_agrupado_B.yaml --split val \\
        --modelo A=../CV/Agrupados/A/best.pt --modelo B=../CV/Agrupados/B/best.pt
    python evaluar_modelo_cv.py --data ... --split test --modelo B=... --confs 0.10 --confirmo-test
"""
import os
import csv
import math
import argparse


def wilson(k, n, z=1.96):
    """Intervalo de confianza de Wilson para una proporción k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - m, c + m)


def imagenes_del_split(data):
    """Lista de imágenes del split (carpeta o lista .txt) resuelta por Ultralytics."""
    from ultralytics.data.utils import IMG_FORMATS
    ruta = data
    if os.path.isdir(ruta):
        return sorted(os.path.join(ruta, f) for f in os.listdir(ruta)
                      if f.rsplit(".", 1)[-1].lower() in IMG_FORMATS)
    base = os.path.dirname(ruta)
    with open(ruta, encoding="utf-8") as fh:
        return [os.path.normpath(os.path.join(base, l.strip())) for l in fh if l.strip()]


def tiene_polvo(img):
    partes = img.replace("\\", "/").rsplit("/images/", 1)
    lab = os.path.splitext(partes[0] + "/labels/" + partes[1])[0] + ".txt"
    return os.path.exists(lab) and os.path.getsize(lab) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="YAML del dataset")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--modelo", action="append", required=True, help="NOMBRE=ruta/best.pt (repetible)")
    ap.add_argument("--confs", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.25, 0.35, 0.50])
    ap.add_argument("--salida", default=None, help="CSV de resultados")
    ap.add_argument("--confirmo-test", action="store_true",
                    help="obligatorio con --split test: el test se usa UNA sola vez")
    args = ap.parse_args()
    if args.split == "test" and not args.confirmo_test:
        raise SystemExit("El test se evalúa una sola vez, con modelo y umbral ya elegidos en "
                         "validación. Si es ese momento, agrega --confirmo-test.")

    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset
    d = check_det_dataset(os.path.abspath(args.data))
    imgs = imagenes_del_split(d[args.split])
    gt = [tiene_polvo(p) for p in imgs]
    n_pos, n_neg = sum(gt), len(gt) - sum(gt)
    print(f">> {args.split}: {len(imgs)} imágenes ({n_pos} con polvo, {n_neg} sin polvo)")

    filas = []
    for spec in args.modelo:
        nombre, ruta = spec.split("=", 1)
        model = YOLO(ruta)
        m = model.val(data=os.path.abspath(args.data), split=args.split, imgsz=640, batch=8,
                      device="cpu", plots=False, verbose=False)
        # Una sola inferencia por imagen con el umbral mínimo; luego se filtra por umbral.
        conf_max = []
        for p in imgs:
            r = model.predict(p, conf=min(args.confs), imgsz=640, device="cpu", verbose=False)[0]
            conf_max.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
        print(f"\n   {nombre} | cajas: P={m.box.mp:.3f} R={m.box.mr:.3f} "
              f"mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f}")
        for c in args.confs:
            pred = [cm >= c for cm in conf_max]
            tp = sum(p and g for p, g in zip(pred, gt))
            fp = sum(p and not g for p, g in zip(pred, gt))
            fn = n_pos - tp
            tn = n_neg - fp
            rec, (rl, rh) = tp / n_pos, wilson(tp, n_pos)
            esp, (el, eh) = tn / n_neg, wilson(tn, n_neg)
            prec = tp / (tp + fp) if tp + fp else float("nan")
            print(f"     conf≥{c:.2f}: recall={rec:.3f} [{rl:.3f}-{rh:.3f}]  "
                  f"especificidad={esp:.3f} [{el:.3f}-{eh:.3f}]  precisión={prec:.3f}  "
                  f"(TP={tp} FN={fn} FP={fp} TN={tn})")
            filas.append(dict(modelo=nombre, split=args.split, conf=c,
                              P_cajas=m.box.mp, R_cajas=m.box.mr, mAP50=m.box.map50,
                              mAP50_95=m.box.map, tp=tp, fn=fn, fp=fp, tn=tn,
                              recall_frame=rec, recall_ic95=f"{rl:.3f}-{rh:.3f}",
                              especificidad_frame=esp, especificidad_ic95=f"{el:.3f}-{eh:.3f}",
                              precision_frame=prec))
    if args.salida:
        with open(args.salida, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
        print(f"\n>> Resultados en {args.salida}")


if __name__ == "__main__":
    main()
