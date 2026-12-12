# -*- coding: utf-8 -*-
"""
fuentes_video.py
================
Fuentes de frames intercambiables para el proceso CV. Todas cumplen la misma
interfaz (`FrameSource.leer() -> (ok, frame_bgr)`) y entregan frames BGR uint8,
la convención de OpenCV/Ultralytics. Así el proceso CV no sabe de dónde vienen
los frames:

    - Picamera2Source       : Camera Module 3 (CSI) en Raspberry Pi OS Bookworm.
                              En ese sistema la cámara CSI va por libcamera y
                              `cv2.VideoCapture(0)` NO la lee; se usa Picamera2.
    - OpenCVSource          : webcam USB o archivo de video.
    - CarpetaImagenesSource : secuencia de imágenes (p. ej. URDE
                              SequentialDataset_7k). Permite probar el proceso CV
                              real en el PC, sin hardware. Solo requiere PIL.

Especificación de fuente (para CLI):  "picam" | "usb:0" | "video:ruta.mp4" | "carpeta:ruta"

Requisitos: numpy + PIL. `picamera2` y `opencv` se importan solo si se usan.
"""
import os
import re
import json
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


class FrameSource:
    """Interfaz común. `finita=True` -> al agotarse, el proceso CV termina."""
    finita = False

    def leer(self):
        """Devuelve (ok, frame_bgr)."""
        raise NotImplementedError

    def cerrar(self):
        pass


@dataclass
class ParametrosCamara:
    """
    Parámetros de captura FIJOS. Deben ser idénticos en todas las corridas de un
    ensayo: si la exposición o el balance de blancos se ajustan solos, cambian con
    el propio polvo y se vuelven una variable oculta para la CV.
    """
    exposicion_us: int
    ganancia_analoga: float
    ganancia_rojo: float
    ganancia_azul: float
    lente_dioptrias: Optional[float] = None   # solo cámaras con autofoco (IMX708)

    def a_controles(self):
        """Controles de Picamera2 que desactivan todo ajuste automático."""
        c = {"AeEnable": False, "AwbEnable": False,
             "ExposureTime": int(self.exposicion_us),
             "AnalogueGain": float(self.ganancia_analoga),
             "ColourGains": (float(self.ganancia_rojo), float(self.ganancia_azul))}
        if self.lente_dioptrias is not None:
            c.update({"AfMode": 0, "LensPosition": float(self.lente_dioptrias)})   # 0 = manual
        return c

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def cargar(cls, ruta):
        with open(ruta, encoding="utf-8") as fh:
            return cls(**json.load(fh))


class Picamera2Source(FrameSource):
    """
    Cámara CSI de Raspberry Pi (Camera Module 3 / IMX708, o la original OV5647) por
    libcamera, con parámetros de captura fijos:

    - Si `archivo_parametros` existe, se cargan esos valores y se aplican.
    - Si no existe, la cámara se auto-ajusta ~2 s con la escena real, se BLOQUEAN
      los valores alcanzados y se guardan en ese archivo. Todas las corridas
      siguientes usan exactamente los mismos. La primera corrida debe hacerse con
      la luz y la escena del ensayo, sin polvo.
    - El foco solo se fija en cámaras con autofoco; la OV5647 tiene foco fijo.
    """
    T_CONVERGENCIA_S = 2.0

    # 1296x972 (4:3) usa el modo binned 2x2 de la OV5647: sensor COMPLETO (sin recorte) y
    # mejor relación señal/ruido. Con 1280x720 (16:9) la cámara elige su modo 1920x1080,
    # que recorta los bordes del sensor y pierde ~1/4 del campo de visión.
    def __init__(self, ancho=1296, alto=972, archivo_parametros=None):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        # En Picamera2, "RGB888" entrega los bytes en orden [B, G, R]:
        # ya es BGR para OpenCV/YOLO, no hay que convertir.
        cfg = self.cam.create_video_configuration(main={"size": (ancho, alto),
                                                        "format": "RGB888"})
        self.cam.configure(cfg)
        self.cam.start()
        self.parametros = self._fijar_parametros(archivo_parametros)

    def _tiene_autofoco(self):
        return "AfMode" in self.cam.camera_controls

    def _fijar_parametros(self, archivo):
        if archivo and os.path.exists(archivo):
            p = ParametrosCamara.cargar(archivo)
        else:
            if self._tiene_autofoco():
                self.cam.set_controls({"AfMode": 1})          # 1 = un ciclo de autofoco
                self.cam.autofocus_cycle()
            time.sleep(self.T_CONVERGENCIA_S)                 # exposición y blancos convergen
            md = self.cam.capture_metadata()
            rojo, azul = md["ColourGains"]
            lente = md.get("LensPosition") if self._tiene_autofoco() else None
            p = ParametrosCamara(int(md["ExposureTime"]), float(md["AnalogueGain"]),
                                 float(rojo), float(azul),
                                 None if lente is None else float(lente))
            if archivo:
                p.guardar(archivo)
        if not self._tiene_autofoco():
            p.lente_dioptrias = None                          # p. ej. OV5647: foco fijo
        self.cam.set_controls(p.a_controles())
        return p

    def leer(self):
        return True, self.cam.capture_array()

    def cerrar(self):
        self.cam.stop()
        self.cam.close()


class OpenCVSource(FrameSource):
    """Webcam USB (origen entero) o archivo de video (origen ruta)."""

    def __init__(self, origen=0, ancho=1280, alto=720):
        import cv2
        self.cap = cv2.VideoCapture(origen)
        self.finita = not isinstance(origen, int)
        if isinstance(origen, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)

    def leer(self):
        return self.cap.read()

    def cerrar(self):
        self.cap.release()


def _clave_numerica(ruta):
    """Orden natural: '2.jpg' antes que '10.jpg'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(ruta))]


class CarpetaImagenesSource(FrameSource):
    """Recorre las imágenes de una carpeta en orden natural, como si fuera video."""
    finita = True
    EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(self, carpeta):
        self.rutas = sorted((os.path.join(carpeta, f) for f in os.listdir(carpeta)
                             if f.lower().endswith(self.EXTENSIONES)), key=_clave_numerica)
        if not self.rutas:
            raise FileNotFoundError(f"sin imágenes en {carpeta!r}")
        self.i = 0

    def leer(self):
        from PIL import Image
        if self.i >= len(self.rutas):
            return False, None
        with Image.open(self.rutas[self.i]) as im:
            rgb = np.asarray(im.convert("RGB"))
        self.i += 1
        return True, np.ascontiguousarray(rgb[:, :, ::-1])     # RGB -> BGR


def crear_fuente(spec, archivo_parametros=None):
    """
    Construye la fuente a partir de su especificación de texto. `archivo_parametros`
    solo aplica a "picam" (parámetros de captura fijos, ver Picamera2Source).
    """
    if spec == "picam":
        return Picamera2Source(archivo_parametros=archivo_parametros)
    tipo, _, valor = spec.partition(":")
    if tipo == "usb":
        return OpenCVSource(int(valor or 0))
    if tipo == "video":
        return OpenCVSource(valor)
    if tipo == "carpeta":
        return CarpetaImagenesSource(valor)
    raise ValueError(f"fuente {spec!r} desconocida; use picam | usb:N | video:ruta | carpeta:ruta")


def guardar_frame(frame_bgr, ruta, calidad=85):
    """Guarda un frame BGR como JPEG (para construir el dataset propio de laboratorio)."""
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1])).save(ruta, quality=calidad)
