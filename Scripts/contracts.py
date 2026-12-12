# -*- coding: utf-8 -*-
"""
contracts.py
============
Contratos de datos (dataclasses) compartidos entre los módulos del sistema.
Fijar aquí las estructuras que cruzan entre procesos permite que cada módulo se
desarrolle y pruebe de forma independiente, y garantiza que todos hablen el mismo
"idioma" de datos.

Principio: los contratos llevan SIEMPRE los datos crudos del sensor, no solo los
calibrados. La calibración puede rehacerse fuera de línea; un dato crudo perdido
no se recupera.

Usado por:
    - esqueleto_integracion.py  (proceso LCS, CV e integrador)
    - cv_postproc.py            (produce CVDetection)
    - almacenamiento.py         (persiste las tres estructuras)
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class RawLCSReading:
    """
    Lectura del módulo LCS: crudos completos + calibración en línea.
    Unidades: PM en µg/m³, temperatura en °C, humedad relativa en % (0-100).
    """
    ts: float           # epoch (s). Para el desfase de sincronización conviene un
    pm1_raw: float      #   reloj monótono; epoch/RTC para almacenar.
    pm25_raw: float     # valores "atmosféricos" del sensor
    pm10_raw: float
    temp_c: float
    rh_pct: float
    checksum_ok: bool
    pm25_cal: float     # concentración calibrada en línea (ver calibrator.py)
    pm10_cal: float
    calibration_method: str = "sin_calibrar"  # "sin_calibrar" | "rf" | "kohler_fallback"
    # Crudos adicionales del sensor, para calibrar fuera de línea (None en simulación)
    pm1_cf1: Optional[int] = None
    pm25_cf1: Optional[int] = None
    pm10_cf1: Optional[int] = None
    # Conteos por 0.1 L: (>0.3, >0.5, >1.0, >2.5, >5.0, >10 µm). En el PMS5003T
    # los dos últimos son None (esos bytes llevan temperatura y humedad).
    conteos: Optional[tuple] = None
    # Ambiente medido por el sensor SHT externo (SHT3x/SHT4x), junto a la entrada del PMS (None si no
    # hay SHT o falló la lectura). temp_c / rh_pct de arriba son las del PMS5003T;
    # guardar ambas permite la validación cruzada (ensayo E0).
    temp_ext_c: Optional[float] = None
    rh_ext_pct: Optional[float] = None


@dataclass
class CVDetection:
    """Resultado del módulo de visión computacional para un frame."""
    ts: float
    hay_polvo: bool
    area_relativa: float    # fracción del frame cubierta por polvo, 0.0-1.0
    n_boxes: int
    confianza_max: float
    inference_ms: float
    frame_path: Optional[str] = None  # frame guardado en disco (para el dataset propio)


@dataclass
class Evento:
    """
    Marca manual durante una corrida (ensayo E6): el instante exacto de una
    inyección de polvo, o una nota del operador. Es la "verdad de terreno"
    temporal para medir el retardo entre la CV y el LCS.
    """
    ts: float
    tipo: str               # "inyeccion" | "nota"
    nota: str = ""


@dataclass
class UnifiedRecord:
    """
    Registro unificado (Tabla 6.2): LCS + CV emparejados + nivel de alerta +
    desfase temporal de la sincronización. `cv` puede ser None cuando la lectura
    LCS no encontró una detección CV dentro de la ventana de tolerancia.
    """
    lcs: RawLCSReading
    cv: Optional[CVDetection]
    nivel_alerta: str
    desfase_sync_s: float

    def to_row(self):
        """
        Aplana el registro a una tupla para la tabla `mediciones` (el orden de
        columnas lo fija almacenamiento.COLUMNAS_MEDICIONES, sin el run_id).
        """
        hay = self.cv.hay_polvo if self.cv else False
        area = self.cv.area_relativa if self.cv else 0.0
        conf = self.cv.confianza_max if self.cv else 0.0
        return (self.lcs.ts, self.lcs.pm25_cal, self.lcs.pm10_cal,
                self.lcs.temp_c, self.lcs.rh_pct,
                int(hay), area, conf,
                self.nivel_alerta, self.desfase_sync_s,
                self.lcs.calibration_method)
