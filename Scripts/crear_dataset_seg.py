# -*- coding: utf-8 -*-
"""
crear_dataset_seg.py
====================
Crea el split agrupado A en formato de SEGMENTACIÓN YOLO (polígonos) a partir de
las máscaras originales de URDE, para entrenar YOLOv8n-seg.

Mismo preprocesamiento que las cajas de detección (urde_mask_to_bbox.py: umbral
127, apertura + cierre 3x3, contornos externos con área >= 0,1 % del frame): cada
polígono corresponde exactamente a una caja de las etiquetas de detección. Se
verifica que el número de polígonos coincida con el de cajas en cada imagen.

Uso (desde Scripts/):
    python crear_dataset_seg.py
Salida:
    dataset_yolo_seg/  (images/, labels/, listas .txt y data_seg_A.yaml)
"""
import os
import shutil
import cv2
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
ORIGEN = os.path.join(AQUI, "dataset_yolo")
DESTINO = os.path.join(AQUI, "dataset_yolo_seg")
URDE = os.path.join(AQUI, "..", "URDEdataset_r2", "URDEdataset_r2")
LISTAS = ["agrupado_train_A.txt", "agrupado_val.txt", "agrupado_test.txt"]
MIN_AREA, UMBRAL, KERNEL = 0.001, 127, 3        # = urde_mask_to_bbox.py por defecto
EPS_FRAC = 0.002                                # simplificación: 0,2 % del perímetro


def ruta_mascara(nombre):
    if nombre.startswith("seq_"):
        return os.path.join(URDE, "SequentialDataset_7k", "Segmentation_masks", nombre[4:])
    for sub in ("Training", "Validation"):
        p = os.path.join(URDE, "RandomDataset_897", sub, "Segmentation_masks", nombre)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(nombre)


def poligonos(mask):
    H, W = mask.shape[:2]
    _, bw = cv2.threshold(mask, UMBRAL, 255, cv2.THRESH_BINARY)
    k = np.ones((KERNEL, KERNEL), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    contornos, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    salida = []
    for c in contornos:
        if cv2.contourArea(c) < MIN_AREA * H * W:
            continue
        a = cv2.approxPolyDP(c, EPS_FRAC * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(a) < 3:
            a = c.reshape(-1, 2)
        salida.append(a.astype(float) / [W, H])
    return salida


def main():
    for lista in LISTAS:
        n_img = n_pol = 0
        with open(os.path.join(ORIGEN, lista), encoding="utf-8") as fh:
            rels = [l.strip() for l in fh if l.strip()]
        for rel in rels:
            nombre = os.path.basename(rel)
            src_img = os.path.normpath(os.path.join(ORIGEN, rel))
            dst_img = os.path.normpath(os.path.join(DESTINO, rel))
            lab_rel = os.path.splitext(rel.replace("/images/", "/labels/", 1))[0] + ".txt"
            src_lab = os.path.normpath(os.path.join(ORIGEN, lab_rel))
            dst_lab = os.path.normpath(os.path.join(DESTINO, lab_rel))
            os.makedirs(os.path.dirname(dst_img), exist_ok=True)
            os.makedirs(os.path.dirname(dst_lab), exist_ok=True)
            if not os.path.exists(dst_img):
                shutil.copy2(src_img, dst_img)

            mask = cv2.imread(ruta_mascara(nombre), cv2.IMREAD_GRAYSCALE)
            pols = poligonos(mask)
            with open(src_lab, encoding="utf-8") as fh:
                n_cajas = sum(1 for l in fh if l.strip())
            if len(pols) != n_cajas:
                raise SystemExit(f"{nombre}: {len(pols)} polígonos vs {n_cajas} cajas")
            with open(dst_lab, "w", encoding="utf-8") as fh:
                for p in pols:
                    fh.write("0 " + " ".join(f"{v:.6f}" for v in p.clip(0, 1).flatten()) + "\n")
            n_img += 1
            n_pol += len(pols)
        shutil.copy2(os.path.join(ORIGEN, lista), os.path.join(DESTINO, lista))
        print(f"{lista}: {n_img} imágenes, {n_pol} polígonos (= cajas de detección)")

    with open(os.path.join(DESTINO, "data_seg_A.yaml"), "w", encoding="utf-8") as fh:
        fh.write("# Split agrupado A en segmentación (crear_dataset_seg.py)\n"
                 "# Sin 'path': Ultralytics usa la carpeta de este archivo (sirve en PC y Colab)\n"
                 "train: agrupado_train_A.txt\nval: agrupado_val.txt\ntest: agrupado_test.txt\n"
                 "nc: 1\nnames: ['polvo']\n")
    print("Listo:", DESTINO)


if __name__ == "__main__":
    main()
