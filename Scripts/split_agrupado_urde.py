# -*- coding: utf-8 -*-
"""
split_agrupado_urde.py
======================
Split train/val/test SIN FUGA para el dataset URDE (hallazgo C1 de
REVIEW_ARQUITECTURA.md).

Qué se descubrió al revisar URDE:
    - `RandomDataset_897` es casi un subconjunto de `SequentialDataset_7k`: 797 de
      897 imágenes tienen una copia (≤ 20 bits de dHash) en la secuencia. Agregar
      frames `seq_` al entrenamiento metía copias de las imágenes de validación.
    - La cámara va montada en un vehículo en movimiento; la numeración de la
      secuencia sigue el tiempo: frames a 1 índice difieren ~60 bits y a ≥ 300
      índices ya no se parecen (~117 bits, nivel de imágenes no relacionadas).

Estrategia (split por bloques, estándar para datos ordenados en el tiempo):
    1. Cada imagen etiquetada se ubica en el eje temporal de la secuencia
       (frames `seq_` por su número; imágenes aleatorias por su copia más cercana).
    2. El eje se divide en bloques contiguos; algunos bloques van a validación y
       test. Una ZONA DE SEPARACIÓN a cada lado de esos bloques se excluye del
       entrenamiento.
    3. Validación y test usan todo lo etiquetado de sus bloques (sin duplicados);
       las imágenes aleatorias sin copia en la secuencia (origen desconocido) van
       solo a entrenamiento.
    4. Dos sets de entrenamiento que difieren en UNA sola variable:
         A = solo imágenes aleatorias      (configuración del V1)
         B = A + frames `seq_`             (configuración del V5)
       con la MISMA validación y el MISMO test.

Salidas (en dataset_yolo/, rutas relativas -> sirve igual en el PC y en Colab):
    agrupado_train_A.txt, agrupado_train_B.txt, agrupado_val.txt, agrupado_test.txt
    data_agrupado_A.yaml, data_agrupado_B.yaml, agrupado_split.csv

Requisitos: numpy, pillow.
Uso:
    python split_agrupado_urde.py
    python split_agrupado_urde.py --bloque 400 --separacion 150 --semilla 0
"""
import os
import re
import csv
import argparse

import numpy as np
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(AQUI, "dataset_yolo")
URDE = os.path.join(os.path.dirname(AQUI), "URDEdataset_r2", "URDEdataset_r2")
SEQ_DIR = os.path.join(URDE, "SequentialDataset_7k", "Original_input")
CACHE = os.path.join(DATASET, "_cache_dhash_seq.npz")
IMG = re.compile(r"^(seq_)?(\d+)\.(jpg|jpeg|png)$", re.I)
UMBRAL_COPIA = 20       # bits (de 256) para considerar que dos imágenes son la misma


def dhash(ruta):
    """Hash perceptual de diferencias horizontales: 16x16 = 256 bits."""
    with Image.open(ruta) as im:
        a = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def empaquetar(H):
    return np.packbits(H, axis=1).view(np.uint64)


def distancias(Pa, Pb):
    """Matriz de distancias de Hamming entre dos conjuntos empaquetados."""
    return np.bitwise_count(Pa[:, None, :] ^ Pb[None, :, :]).sum(axis=2)


def hashes_secuencia():
    """dHash de los 7311 frames de la secuencia, en orden temporal (con caché)."""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return z["idx"], z["H"]
    nombres = [f for f in os.listdir(SEQ_DIR) if IMG.match(f)]
    idx = np.array(sorted(int(IMG.match(f).group(2)) for f in nombres))
    H = np.array([dhash(os.path.join(SEQ_DIR, f"{i}.jpg")) for i in idx])
    np.savez_compressed(CACHE, idx=idx, H=H)
    return idx, H


def inventario():
    """Imágenes etiquetadas del dataset YOLO: (ruta_relativa, origen, número)."""
    items = []
    for sub in ("train", "val"):
        for f in sorted(os.listdir(os.path.join(DATASET, "images", sub))):
            m = IMG.match(f)
            if m:
                origen = "seq" if m.group(1) else "random"
                items.append((f"./images/{sub}/{f}", origen, int(m.group(2))))
    return items


def tiene_polvo(ruta_rel):
    lab = os.path.join(DATASET, ruta_rel.replace("./images/", "labels/").rsplit(".", 1)[0] + ".txt")
    return os.path.exists(lab) and os.path.getsize(lab) > 0


def elegir_bloques(n_bloques, n_val, n_test, rng):
    """Elige bloques de validación y test no adyacentes entre sí."""
    for _ in range(10000):
        cand = rng.choice(np.arange(1, n_bloques - 1), n_val + n_test, replace=False)
        if np.all(np.diff(np.sort(cand)) > 1):
            return set(cand[:n_val].tolist()), set(cand[n_val:].tolist())
    raise RuntimeError("no se encontraron bloques no adyacentes; reduce n_val/n_test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bloque", type=int, default=400, help="frames por bloque")
    ap.add_argument("--separacion", type=int, default=150,
                    help="frames excluidos del entrenamiento a cada lado de val/test")
    ap.add_argument("--n-val", type=int, default=3, help="bloques de validación")
    ap.add_argument("--n-test", type=int, default=3, help="bloques de test")
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.semilla)

    print(">> 1) Hash de la secuencia (eje temporal) ...")
    seq_idx, Hs = hashes_secuencia()
    Ps = empaquetar(Hs)
    pos_de_indice = {int(i): k for k, i in enumerate(seq_idx)}   # número de frame -> posición

    print(">> 2) Ubicando cada imagen etiquetada en el eje temporal ...")
    items = inventario()
    rutas_random = [r for r, o, _ in items if o == "random"]
    Hr = np.array([dhash(os.path.join(DATASET, r)) for r in rutas_random])
    Dr = distancias(empaquetar(Hr), Ps)
    cercano = dict(zip(rutas_random, zip(Dr.argmin(axis=1), Dr.min(axis=1))))

    filas = []
    for ruta, origen, num in items:
        if origen == "seq":
            pos, dist = pos_de_indice[num], 0
        else:
            pos, dist = cercano[ruta]
            pos = int(pos) if dist <= UMBRAL_COPIA else None   # sin copia: origen desconocido
        filas.append(dict(ruta=ruta, origen=origen, pos=pos, dist=int(dist),
                          polvo=tiene_polvo(ruta)))

    print(">> 3) Asignando bloques ...")
    n_bloques = int(np.ceil(len(seq_idx) / args.bloque))
    b_val, b_test = elegir_bloques(n_bloques, args.n_val, args.n_test, rng)
    bloque_de = lambda p: p // args.bloque
    evaluacion = b_val | b_test

    def en_separacion(p):
        """True si p está a menos de `separacion` frames de un bloque de val/test."""
        for b in evaluacion:
            ini, fin = b * args.bloque, (b + 1) * args.bloque - 1
            if ini - args.separacion <= p < ini or fin < p <= fin + args.separacion:
                return True
        return False

    for f in filas:
        p = f["pos"]
        if p is None:
            f["split"] = "train"                       # origen desconocido: solo train
        elif bloque_de(p) in b_val:
            f["split"] = "val"
        elif bloque_de(p) in b_test:
            f["split"] = "test"
        elif en_separacion(p):
            f["split"] = "descartada"                  # zona de separación
        else:
            f["split"] = "train"
        f["bloque"] = None if p is None else int(bloque_de(p))

    # En val/test, una imagen aleatoria y su copia seq_ son la misma: se deja una sola
    vistos = set()
    for f in sorted(filas, key=lambda f: f["origen"] != "random"):   # prioriza la aleatoria
        if f["split"] in ("val", "test"):
            if f["pos"] in vistos:
                f["split"] = "duplicada"
            vistos.add(f["pos"])

    train_A = [f["ruta"] for f in filas if f["split"] == "train" and f["origen"] == "random"]
    train_B = [f["ruta"] for f in filas if f["split"] == "train"]
    val = [f["ruta"] for f in filas if f["split"] == "val"]
    test = [f["ruta"] for f in filas if f["split"] == "test"]

    print(">> 4) Verificando que no quede fuga (casi-copias entre splits) ...")
    todas = train_B + val + test
    Ht = empaquetar(np.array([dhash(os.path.join(DATASET, r)) for r in todas]))
    k1, k2 = len(train_B), len(train_B) + len(val)
    for nombre, sl in (("val", slice(k1, k2)), ("test", slice(k2, None))):
        d = distancias(Ht[sl], Ht[:k1]).min(axis=1)
        print(f"   {nombre}: imágenes con casi-copia (<= 10 bits) en train_B: {(d <= 10).sum()}/{len(d)}"
              f" | distancia mínima mediana: {int(np.median(d))} bits")

    for nombre, lista in (("train_A", train_A), ("train_B", train_B), ("val", val), ("test", test)):
        with open(os.path.join(DATASET, f"agrupado_{nombre}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lista) + "\n")
    for cfg in ("A", "B"):
        with open(os.path.join(DATASET, f"data_agrupado_{cfg}.yaml"), "w", encoding="utf-8") as fh:
            fh.write(f"# Split agrupado sin fuga (split_agrupado_urde.py), configuración {cfg}\n"
                     f"# Sin 'path': Ultralytics usa la carpeta de este archivo (sirve en PC y Colab)\n"
                     f"train: agrupado_train_{cfg}.txt\nval: agrupado_val.txt\ntest: agrupado_test.txt\n"
                     f"nc: 1\nnames: ['polvo']\n")
    with open(os.path.join(DATASET, "agrupado_split.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ruta", "origen", "pos", "dist", "bloque", "split", "polvo"])
        w.writeheader()
        w.writerows(filas)

    print("\n>> Resumen")
    print(f"   bloques de {args.bloque} frames: {n_bloques} | val={sorted(b_val)} test={sorted(b_test)}"
          f" | separación={args.separacion}")
    for nombre, lista in (("train_A", train_A), ("train_B", train_B), ("val", val), ("test", test)):
        n_polvo = sum(tiene_polvo(r) for r in lista)
        print(f"   {nombre:8s}: {len(lista):5d} imágenes ({n_polvo} con polvo, {len(lista) - n_polvo} sin polvo)")
    for estado in ("descartada", "duplicada"):
        print(f"   {estado}: {sum(f['split'] == estado for f in filas)}")
    print(f"   aleatorias sin copia en la secuencia (solo train): "
          f"{sum(f['origen'] == 'random' and f['pos'] is None for f in filas)}")


if __name__ == "__main__":
    main()
