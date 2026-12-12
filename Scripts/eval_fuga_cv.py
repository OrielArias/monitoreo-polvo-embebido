# -*- coding: utf-8 -*-
"""
eval_fuga_cv.py
===============
Mide el efecto de la FUGA DE DATOS entre entrenamiento y validación del modelo CV
(hallazgo C1 de REVIEW_ARQUITECTURA.md), cambiando UNA sola variable: el set de
validación.

    1. Detecta casi-duplicados val <-> train con un hash perceptual (dHash de 256 bits).
    2. Construye la "validación limpia": la misma validación sin las imágenes que
       tienen un casi-duplicado en el entrenamiento.
    3. Evalúa cada modelo (p. ej. V1 y V5) sobre la validación completa y la limpia:
         - métricas de cajas de Ultralytics (P, R, mAP50, mAP50-95), y
         - métricas POR FRAME (¿hay polvo en el frame?), que son las que importan
           para la aplicación: recall, precisión y especificidad.

Si la ventaja de V5 sobre V1 se reduce en la validación limpia, parte de la mejora
atribuida a "más datos" era fuga.

Requisitos: numpy, pillow, ultralytics.
Uso:
    python eval_fuga_cv.py
    python eval_fuga_cv.py --umbral-bits 10 --conf 0.15
"""
import os
import csv
import shutil
import argparse

import numpy as np
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
MEMORIA = os.path.dirname(AQUI)
DATASET = os.path.join(AQUI, "dataset_yolo")
MODELOS = {
    "V1": os.path.join(MEMORIA, "CV", "Run1", "polvo_v1", "weights", "best.pt"),
    "V5": os.path.join(MEMORIA, "CV", "Run5", "best.pt"),
}
SALIDA = os.path.join(MEMORIA, "CV", "eval_fuga")
EXT = (".jpg", ".jpeg", ".png")


def dhash(ruta):
    """Hash perceptual de diferencias horizontales: 16x16 = 256 bits."""
    with Image.open(ruta) as im:
        a = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def listar(carpeta):
    return sorted(f for f in os.listdir(carpeta) if f.lower().endswith(EXT))


def detectar_casi_duplicados(umbral_bits):
    """Devuelve {imagen_val: (distancia_min, vecino_train)}."""
    dir_val = os.path.join(DATASET, "images", "val")
    dir_tr = os.path.join(DATASET, "images", "train")
    tr = listar(dir_tr)
    H = np.array([dhash(os.path.join(dir_tr, f)) for f in tr])
    res = {}
    for f in listar(dir_val):
        d = (H != dhash(os.path.join(dir_val, f))).sum(axis=1)
        i = int(d.argmin())
        res[f] = (int(d[i]), tr[i])
    contaminadas = {f for f, (d, _) in res.items() if d <= umbral_bits}
    return res, contaminadas


def construir_val(nombre, imagenes):
    """Crea un dataset YOLO de solo validación con las imágenes dadas."""
    raiz = os.path.join(SALIDA, f"val_{nombre}")
    for sub in ("images", "labels"):
        d = os.path.join(raiz, sub, "val")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    for f in imagenes:
        shutil.copy2(os.path.join(DATASET, "images", "val", f), os.path.join(raiz, "images", "val", f))
        lab = os.path.splitext(f)[0] + ".txt"
        src = os.path.join(DATASET, "labels", "val", lab)
        dst = os.path.join(raiz, "labels", "val", lab)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            open(dst, "w").close()
    yaml = os.path.join(raiz, "data.yaml")
    with open(yaml, "w", encoding="utf-8") as fh:
        fh.write(f"path: {raiz}\ntrain: images/val\nval: images/val\nnc: 1\nnames: ['polvo']\n")
    return raiz, yaml


def tiene_polvo_gt(raiz, f):
    lab = os.path.join(raiz, "labels", "val", os.path.splitext(f)[0] + ".txt")
    return os.path.exists(lab) and os.path.getsize(lab) > 0


def metricas_por_frame(model, raiz, conf):
    """Frame positivo = al menos una caja con confianza >= conf."""
    tp = fp = fn = tn = 0
    carpeta = os.path.join(raiz, "images", "val")
    for f in listar(carpeta):
        pred = model.predict(os.path.join(carpeta, f), conf=conf, imgsz=640,
                             device="cpu", verbose=False)[0]
        p = len(pred.boxes) > 0
        g = tiene_polvo_gt(raiz, f)
        tp += p and g
        fp += p and not g
        fn += (not p) and g
        tn += (not p) and (not g)
    div = lambda a, b: a / b if b else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                recall_frame=div(tp, tp + fn),
                precision_frame=div(tp, tp + fp),
                especificidad_frame=div(tn, tn + fp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--umbral-bits", type=int, default=20,
                    help="distancia dHash máxima (de 256) para considerar casi-duplicado")
    ap.add_argument("--conf", type=float, default=0.15, help="umbral para métricas por frame")
    args = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)

    print(">> 1) Detectando casi-duplicados val <-> train ...")
    res, contaminadas = detectar_casi_duplicados(args.umbral_bits)
    todas = sorted(res)
    limpias = [f for f in todas if f not in contaminadas]
    print(f"   val total={len(todas)} | contaminadas (<= {args.umbral_bits} bits)={len(contaminadas)}"
          f" | limpias={len(limpias)}")
    with open(os.path.join(SALIDA, "casi_duplicados.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["imagen_val", "distancia_bits", "vecino_train", "contaminada"])
        for f in todas:
            d, v = res[f]
            w.writerow([f, d, v, f in contaminadas])

    sets = {"completa": construir_val("completa", todas),
            "limpia": construir_val("limpia", limpias)}
    for nombre, (raiz, _) in sets.items():
        n_pos = sum(tiene_polvo_gt(raiz, f) for f in listar(os.path.join(raiz, "images", "val")))
        print(f"   val {nombre}: {n_pos} con polvo / "
              f"{len(listar(os.path.join(raiz, 'images', 'val'))) - n_pos} sin polvo")

    print(">> 2) Evaluando modelos (CPU) ...")
    from ultralytics import YOLO
    filas = []
    for mod, ruta in MODELOS.items():
        model = YOLO(ruta)
        for nombre, (raiz, yaml) in sets.items():
            m = model.val(data=yaml, split="val", imgsz=640, batch=8, device="cpu",
                          plots=False, verbose=False, project=SALIDA, name=f"{mod}_{nombre}",
                          exist_ok=True)
            fr = metricas_por_frame(model, raiz, args.conf)
            fila = dict(modelo=mod, validacion=nombre,
                        P_cajas=m.box.mp, R_cajas=m.box.mr,
                        mAP50=m.box.map50, mAP50_95=m.box.map, **fr)
            filas.append(fila)
            print(f"   {mod} | {nombre:8s} | mAP50={fila['mAP50']:.3f} mAP50-95={fila['mAP50_95']:.3f}"
                  f" | recall_frame={fr['recall_frame']:.3f} precision_frame={fr['precision_frame']:.3f}"
                  f" especificidad_frame={fr['especificidad_frame']:.3f}")

    with open(os.path.join(SALIDA, "resultados.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"\n>> Resultados en {SALIDA}")


if __name__ == "__main__":
    main()
