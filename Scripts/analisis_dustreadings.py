# -*- coding: utf-8 -*-
"""
analisis_dustreadings.py
========================
¿Se correlaciona el área de polvo vista por la cámara con la concentración medida
por un instrumento de referencia? Usa los 65 pares imagen <-> DustTrak DRX de
URDE (`DustReadings`), sin hardware propio.

Se comparan tres medidas de área contra PM10, cambiando UNA cosa a la vez:
    1. % de píxeles de polvo REAL (máscara de segmentación)  -> techo teórico
       (lo que correlacionan de Silva et al.).
    2. % de área de las CAJAS reales (máscara -> cajas, misma conversión que las
       etiquetas de entrenamiento)                            -> cuánto se pierde
       por representar el polvo con cajas.
    3. % de área de las cajas PREDICHAS por el modelo          -> error del modelo.

Imágenes cuyo casi-duplicado estuvo en el entrenamiento del modelo se marcan como
"contaminadas" y se reportan aparte (lección de la fuga, hallazgo C1).

Unidades: el DustTrak DRX reporta PM1 / PM2.5 / PM4 / PM10 / total en mg/m³.

Requisitos: numpy, pillow, opencv, scipy, matplotlib, openpyxl, ultralytics.
Uso:
    python analisis_dustreadings.py --modelo ../CV/Run5/best.pt
    python analisis_dustreadings.py --modelo RUTA --train-lista agrupado_train_B.txt
"""
import os
import csv
import argparse

import numpy as np
import cv2
import openpyxl
from PIL import Image
from scipy.stats import spearmanr, pearsonr

from cv_postproc import area_union, crear_detector, CONF_POR_DEFECTO
from urde_mask_to_bbox import mascara_a_cajas

AQUI = os.path.dirname(os.path.abspath(__file__))
MEMORIA = os.path.dirname(AQUI)
DR = os.path.join(MEMORIA, "URDEdataset_r2", "URDEdataset_r2", "DustReadings")
DATASET = os.path.join(AQUI, "dataset_yolo")
SALIDA = os.path.join(MEMORIA, "CV", "dustreadings")
UMBRAL_COPIA = 20       # bits de dHash (de 256)


def leer_excel():
    ws = openpyxl.load_workbook(os.path.join(DR, "Dust_Readings",
                                             "Dust concetrations and % dust pixels.xlsx"),
                                data_only=True).active
    datos = {}
    for r in list(ws.iter_rows(values_only=True))[1:]:
        if r[0]:
            datos[r[0]] = dict(pct_pixel_excel=r[1], escala=r[2], pct_pixel_ajustado=r[3],
                               pm1=r[4], pm25=r[5], pm4=r[6], pm10=r[7], pm_total=r[8])
    return datos


def dhash(ruta):
    with Image.open(ruta) as im:
        a = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def empaquetar(H):
    return np.packbits(np.array(H), axis=1).view(np.uint64)


def rutas_entrenamiento(lista):
    """Imágenes que el modelo vio: una lista .txt (split agrupado) o todo dataset_yolo."""
    if lista:
        with open(os.path.join(DATASET, lista), encoding="utf-8") as fh:
            return [os.path.join(DATASET, l.strip().lstrip("./")) for l in fh if l.strip()]
    rutas = []
    for sub in ("train", "val"):
        d = os.path.join(DATASET, "images", sub)
        rutas += [os.path.join(d, f) for f in os.listdir(d)]
    return rutas


def correlaciones(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p_rho = spearmanr(x, y)
    r, p_r = pearsonr(x, y)
    return rho, p_rho, r, p_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="pesos YOLO (.pt / NCNN)")
    ap.add_argument("--train-lista", default=None,
                    help="lista .txt del entrenamiento del modelo (por defecto: todo dataset_yolo)")
    ap.add_argument("--conf", type=float, default=CONF_POR_DEFECTO)
    ap.add_argument("--salida", default=SALIDA, help="carpeta de resultados")
    args = ap.parse_args()
    salida = args.salida
    os.makedirs(salida, exist_ok=True)

    excel = leer_excel()
    dir_img = os.path.join(DR, "Max_Dust_Images")
    dir_mask = os.path.join(DR, "Segmentation_masks")
    clave_de = lambda f: os.path.splitext(f)[0].replace(" ", "-")   # 'MVI_8973 28' -> 'MVI_8973-28'
    # URDE trae algunos nombres inconsistentes entre imagen, máscara y Excel (otro
    # número de frame o de video). Solo se usan los pares que coinciden EXACTO.
    todas = sorted(f for f in os.listdir(dir_img) if f.lower().endswith(".jpg"))
    imagenes = [f for f in todas if clave_de(f) in excel and
                os.path.exists(os.path.join(dir_mask, f"{clave_de(f)}_OtsuTH.png"))]
    excluidas = sorted(clave_de(f) for f in todas if f not in imagenes)
    print(f">> Pares imagen-máscara-Excel exactos: {len(imagenes)}/{len(todas)}"
          f" | excluidos por nombre inconsistente: {excluidas}")

    print(">> Marcando imágenes vistas en el entrenamiento ...")
    Ht = empaquetar([dhash(p) for p in rutas_entrenamiento(args.train_lista)])
    Hm = empaquetar([dhash(os.path.join(dir_img, f)) for f in imagenes])
    dist_min = np.bitwise_count(Hm[:, None, :] ^ Ht[None, :, :]).sum(axis=2).min(axis=1)

    print(">> Midiendo áreas (real y predicha) ...")
    detector = crear_detector(args.modelo)
    filas = []
    for f, dmin in zip(imagenes, dist_min):
        clave = clave_de(f)
        mask = cv2.imread(os.path.join(dir_mask, f"{clave}_OtsuTH.png"), cv2.IMREAD_GRAYSCALE)
        H, W = mask.shape
        pct_pixel = 100.0 * (mask > 127).mean()
        cajas_gt = [c[4] for c in mascara_a_cajas(mask, 0.001, 127, False, 3)]
        pct_caja_gt = 100.0 * area_union([(x, y, x + w, y + h) for x, y, w, h in cajas_gt], W, H)
        frame = cv2.imread(os.path.join(dir_img, f))            # BGR
        det = detector.detectar(frame, conf=args.conf)
        filas.append(dict(imagen=clave, contaminada=bool(dmin <= UMBRAL_COPIA), dist_train=int(dmin),
                          pct_pixel_real=pct_pixel, pct_caja_real=pct_caja_gt,
                          pct_caja_pred=100.0 * det.area_relativa, conf_max=det.confianza_max,
                          **excel[clave]))

    # Chequeo de consistencia: el % de píxeles medido debe coincidir con el del Excel
    dif = np.array([abs(r["pct_pixel_real"] - r["pct_pixel_excel"]) for r in filas])
    print(f"   consistencia máscaras vs Excel: diferencia media {dif.mean():.3f} puntos porcentuales")

    with open(os.path.join(salida, "dustreadings.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    medidas = [("pct_pixel_real", "% píxeles de polvo (real)"),
               ("pct_caja_real", "% área de cajas (real)"),
               ("pct_caja_pred", "% área de cajas (predicha)")]
    grupos = {"todas": filas, "no contaminadas": [r for r in filas if not r["contaminada"]]}
    print(f"\n>> Correlación con PM10 (n total={len(filas)}, "
          f"contaminadas={sum(r['contaminada'] for r in filas)})")
    resumen = []
    for gnom, g in grupos.items():
        for clave, nombre in medidas:
            rho, p_rho, r, p_r = correlaciones([x[clave] for x in g], [x["pm10"] for x in g])
            resumen.append(dict(grupo=gnom, n=len(g), medida=nombre, spearman=rho, p_spearman=p_rho,
                                pearson=r, p_pearson=p_r))
            print(f"   {gnom:16s} n={len(g):2d} | {nombre:28s} | Spearman ρ={rho:5.2f} (p={p_rho:.1e})"
                  f" | Pearson r={r:5.2f} (p={p_r:.1e})")
    with open(os.path.join(salida, "correlaciones.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    pm10 = np.array([r["pm10"] for r in filas])
    cont = np.array([r["contaminada"] for r in filas])
    for ax, (clave, nombre) in zip(axs, medidas):
        x = np.array([r[clave] for r in filas])
        ax.scatter(x[~cont], pm10[~cont], s=28, color="#1F7A6D", label="no contaminada")
        ax.scatter(x[cont], pm10[cont], s=34, marker="x", color="#C0392B",
                   label="vista en entrenamiento")
        rho = spearmanr(x[~cont], pm10[~cont])[0]
        ax.set_title(f"{nombre}\nSpearman ρ = {rho:.2f} (no contaminadas)", fontsize=10)
        ax.set_xlabel("% del frame")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("PM10 DustTrak [mg/m³]")
    axs[0].legend(fontsize=8)
    fig.suptitle("URDE DustReadings: área de polvo en imagen vs concentración de referencia",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "area_vs_pm10.png"), dpi=150)
    print(f"\n>> Resultados en {salida}")


if __name__ == "__main__":
    main()
