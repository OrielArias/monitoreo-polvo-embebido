# -*- coding: utf-8 -*-
"""
unir_cajas_dataset.py
=====================
Crea una copia del split agrupado (configuración A) en la que cada frame con polvo
tiene UNA sola caja: la que encierra todas sus cajas originales (misma definición
que `unir` en analisis_map_iou.py). Los frames sin polvo siguen con etiqueta vacía.

Experimento "cajas unidas": cambia SOLO las etiquetas (train y val). Imágenes,
split, modelo e hiperparámetros quedan iguales a A. No modifica el dataset original.

Uso (desde Scripts/):
    python unir_cajas_dataset.py
Salida:
    dataset_yolo_unidas/  (images/, labels/, listas .txt y data_unidas_A.yaml)
"""
import os
import shutil

ORIGEN = "dataset_yolo"
DESTINO = "dataset_yolo_unidas"
LISTAS = ["agrupado_train_A.txt", "agrupado_val.txt", "agrupado_test.txt"]


def ruta_label(img_rel):
    partes = img_rel.replace("\\", "/").rsplit("/images/", 1)
    return os.path.splitext(partes[0] + "/labels/" + partes[1])[0] + ".txt"


def unir(lineas):
    """Lista de 'cls cx cy w h' -> una línea con la caja envolvente (YOLO normalizado)."""
    x1s, y1s, x2s, y2s = [], [], [], []
    for l in lineas:
        _, cx, cy, w, h = map(float, l.split()[:5])
        x1s.append(cx - w / 2); y1s.append(cy - h / 2)
        x2s.append(cx + w / 2); y2s.append(cy + h / 2)
    x1, y1 = max(0.0, min(x1s)), max(0.0, min(y1s))
    x2, y2 = min(1.0, max(x2s)), min(1.0, max(y2s))
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"


def main():
    for lista in LISTAS:
        n_img = n_polvo = cajas_antes = 0
        with open(os.path.join(ORIGEN, lista), encoding="utf-8") as fh:
            imgs = [l.strip() for l in fh if l.strip()]
        for rel in imgs:
            src_img = os.path.normpath(os.path.join(ORIGEN, rel))
            dst_img = os.path.normpath(os.path.join(DESTINO, rel))
            src_lab = os.path.normpath(os.path.join(ORIGEN, ruta_label(rel)))
            dst_lab = os.path.normpath(os.path.join(DESTINO, ruta_label(rel)))
            os.makedirs(os.path.dirname(dst_img), exist_ok=True)
            os.makedirs(os.path.dirname(dst_lab), exist_ok=True)
            if not os.path.exists(dst_img):
                shutil.copy2(src_img, dst_img)
            lineas = []
            if os.path.exists(src_lab):
                with open(src_lab, encoding="utf-8") as fh:
                    lineas = [l for l in fh if l.strip()]
            with open(dst_lab, "w", encoding="utf-8") as fh:
                if lineas:
                    fh.write(unir(lineas))
            n_img += 1
            if lineas:
                n_polvo += 1
                cajas_antes += len(lineas)
        shutil.copy2(os.path.join(ORIGEN, lista), os.path.join(DESTINO, lista))
        print(f"{lista}: {n_img} imágenes, {n_polvo} con polvo, "
              f"cajas por frame con polvo {cajas_antes / max(n_polvo, 1):.2f} -> 1,00")

    with open(os.path.join(DESTINO, "data_unidas_A.yaml"), "w", encoding="utf-8") as fh:
        fh.write("# Split agrupado A con cajas unidas (unir_cajas_dataset.py)\n"
                 "# Sin 'path': Ultralytics usa la carpeta de este archivo (sirve en PC y Colab)\n"
                 "train: agrupado_train_A.txt\nval: agrupado_val.txt\ntest: agrupado_test.txt\n"
                 "nc: 1\nnames: ['polvo']\n")
    print("Listo:", os.path.abspath(DESTINO))


if __name__ == "__main__":
    main()
