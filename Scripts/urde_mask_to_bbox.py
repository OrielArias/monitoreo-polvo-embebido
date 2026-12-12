# -*- coding: utf-8 -*-
"""
urde_mask_to_bbox.py
====================
Convierte las MÁSCARAS de segmentación del dataset URDE (polvo pixel a pixel)
en anotaciones de BOUNDING BOX en formato YOLO, listas para entrenar YOLOv8-nano.

Pipeline:
    máscara binaria  --(findContours)-->  contornos  --(boundingRect)-->  cajas
    caja (x,y,w,h en px)  --normalizar-->  (cx, cy, w, h) en [0,1]  -> etiqueta YOLO

Además:
    - Filtra contornos muy pequeños (ruido).
    - Empareja cada máscara con su imagen por nombre de archivo.
    - Divide el dataset en train/val/test (70/20/10) en estructura YOLO.
    - Genera data.yaml y guarda imágenes de verificación con las cajas dibujadas.

Requisitos:
    pip install opencv-python numpy

Uso típico (ajusta las rutas a donde descargaste URDE):
    python urde_mask_to_bbox.py --images ./URDE/images --masks ./URDE/masks --out ./dataset_yolo

Notas:
    - URDE es segmentación binaria: en la máscara, el polvo suele ser blanco (255)
      y el fondo negro (0). Si en tu copia es al revés, usa --invert.
    - 1 sola clase: "polvo" (id 0).
    - Ajusta --min-area si aparecen cajas espurias o se pierden nubes tenues.
"""
import os
import glob
import argparse
import random
import shutil
import cv2
import numpy as np

IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
MASK_SUFFIXES = ["_mask", "-mask", "_gt", "-gt", "_label", "-label", "_seg", ""]


def encontrar_imagen(mask_path, images_dir):
    """Empareja una máscara con su imagen probando sufijos y extensiones comunes."""
    stem = os.path.splitext(os.path.basename(mask_path))[0]
    for suf in MASK_SUFFIXES:
        base = stem[:-len(suf)] if suf and stem.endswith(suf) else stem
        for ext in IMG_EXTS:
            cand = os.path.join(images_dir, base + ext)
            if os.path.exists(cand):
                return cand, base
    return None, stem


def mascara_a_cajas(mask, min_area_frac, thresh, invert, kernel):
    """Devuelve lista de cajas YOLO (cx, cy, w, h) normalizadas a [0,1]."""
    H, W = mask.shape[:2]
    if invert:
        mask = 255 - mask
    _, bw = cv2.threshold(mask, thresh, 255, cv2.THRESH_BINARY)
    if kernel > 0:
        k = np.ones((kernel, kernel), np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)   # quita motas
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)  # cierra huecos
    contornos, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * H * W
    cajas = []
    for c in contornos:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        cajas.append((cx, cy, w / W, h / H, (x, y, w, h)))
    return cajas


def dibujar_verificacion(img_path, cajas, out_path):
    """Guarda la imagen con las cajas dibujadas para revisar visualmente."""
    img = cv2.imread(img_path)
    if img is None:
        return
    for (_, _, _, _, (x, y, w, h)) in cajas:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 255), 2)
    cv2.imwrite(out_path, img)


def main():
    ap = argparse.ArgumentParser(description="URDE máscara -> bounding box (YOLO)")
    ap.add_argument("--images", required=True, help="carpeta con las imágenes RGB")
    ap.add_argument("--masks", required=True, help="carpeta con las máscaras de segmentación")
    ap.add_argument("--out", required=True, help="carpeta de salida (dataset YOLO)")
    ap.add_argument("--min-area", type=float, default=0.001,
                    help="área mínima de una caja como fracción del frame (default 0.001)")
    ap.add_argument("--thresh", type=int, default=127, help="umbral de binarización 0-255")
    ap.add_argument("--kernel", type=int, default=3, help="tamaño de morfología (0 = desactivar)")
    ap.add_argument("--invert", action="store_true", help="usar si el polvo es negro y el fondo blanco")
    ap.add_argument("--val", type=float, default=0.20, help="fracción de validación")
    ap.add_argument("--test", type=float, default=0.10, help="fracción de test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=["auto", "train", "val", "test"], default="auto",
                    help="auto = split aleatorio val/test; o fuerza TODO a un split "
                         "(para respetar un split oficial ya definido)")
    ap.add_argument("--subsample", type=int, default=1,
                    help="conserva 1 de cada N máscaras (por orden numérico); útil para "
                         "datasets secuenciales redundantes (ej. --subsample 10)")
    ap.add_argument("--prefix", type=str, default="",
                    help="prefijo para los nombres de salida; evita colisiones al mezclar "
                         "datasets que comparten numeración (ej. --prefix seq_)")
    ap.add_argument("--viz", type=int, default=12, help="cuántas imágenes de verificación guardar")
    args = ap.parse_args()

    random.seed(args.seed)

    # Estructura de salida YOLO
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)
    viz_dir = os.path.join(args.out, "_verificacion")
    os.makedirs(viz_dir, exist_ok=True)

    # Reunir máscaras
    masks = []
    for ext in IMG_EXTS:
        masks += glob.glob(os.path.join(args.masks, "**", "*" + ext), recursive=True)

    # Orden NUMÉRICO (0,1,2,...,10,11 en vez de 0,1,10,11,2) para submuestreo por secuencia
    def _num_key(p):
        s = os.path.splitext(os.path.basename(p))[0]
        try:
            return (0, int(s))
        except ValueError:
            return (1, s)
    masks = sorted(set(masks), key=_num_key)
    if not masks:
        print("[ERROR] No se encontraron máscaras en", args.masks)
        return

    # Submuestreo: 1 de cada N (reduce redundancia de datasets secuenciales)
    if args.subsample > 1:
        masks = masks[::args.subsample]
        print(f"[submuestreo] 1 de cada {args.subsample} -> {len(masks)} máscaras")

    # Emparejar y decidir split
    if args.split == "auto":
        random.shuffle(masks)
        n = len(masks)
        n_test = int(n * args.test)
        n_val = int(n * args.val)
        split_de = {}
        for i, m in enumerate(masks):
            split_de[m] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    else:
        # Todo al split indicado (respeta un split oficial ya definido)
        split_de = {m: args.split for m in masks}

    total_cajas = 0
    sin_polvo = 0
    procesadas = 0
    viz_guardadas = 0
    split_count = {"train": 0, "val": 0, "test": 0}

    for m in masks:
        img_path, base = encontrar_imagen(m, args.images)
        if img_path is None:
            print("[aviso] sin imagen para la máscara:", os.path.basename(m))
            continue
        mask = cv2.imread(m, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print("[aviso] no se pudo leer la máscara:", m)
            continue

        cajas = mascara_a_cajas(mask, args.min_area, args.thresh, args.invert, args.kernel)
        split = split_de[m]
        base_out = args.prefix + base   # prefijo opcional para evitar colisiones

        # Copiar imagen
        dst_img = os.path.join(args.out, "images", split, base_out + os.path.splitext(img_path)[1])
        shutil.copy(img_path, dst_img)

        # Escribir etiqueta YOLO (clase 0 = polvo). Si no hay polvo, archivo vacío.
        dst_lbl = os.path.join(args.out, "labels", split, base_out + ".txt")
        with open(dst_lbl, "w") as f:
            for (cx, cy, w, h, _) in cajas:
                f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        total_cajas += len(cajas)
        if len(cajas) == 0:
            sin_polvo += 1
        procesadas += 1
        split_count[split] += 1

        # Verificación visual
        if viz_guardadas < args.viz and cajas:
            dibujar_verificacion(img_path, cajas, os.path.join(viz_dir, base_out + "_check.jpg"))
            viz_guardadas += 1

    # data.yaml para Ultralytics
    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("nc: 1\n")
        f.write("names: ['polvo']\n")

    print("\n=========== RESUMEN ===========")
    print(f"Máscaras procesadas : {procesadas}")
    print(f"Cajas totales       : {total_cajas}")
    print(f"Promedio cajas/img  : {total_cajas / max(procesadas,1):.2f}")
    print(f"Imágenes sin polvo  : {sin_polvo}")
    print(f"Split               : train/val/test = "
          f"{split_count['train']}/{split_count['val']}/{split_count['test']}")
    print(f"data.yaml           : {yaml_path}")
    print(f"Verificación visual : {viz_dir}  ({viz_guardadas} imágenes)")
    print("================================")
    print("Siguiente paso:  yolo detect train data=%s model=yolov8n.pt epochs=50 imgsz=640"
          % yaml_path)


if __name__ == "__main__":
    main()
