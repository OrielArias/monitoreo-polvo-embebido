# -*- coding: utf-8 -*-
"""
lcs_reader.py
=============
Módulo de ADQUISICIÓN del sensor LCS Plantower por UART. Soporta dos variantes:

    - "5003"  : PMS5003 estándar (12 campos de partículas).
    - "5003T" : PMS5003T, que REEMPLAZA los conteos >5.0 µm y >10 µm por
                TEMPERATURA y HUMEDAD relativa (bytes 24-27). Es la variante
                comprada para este proyecto, porque la corrección κ-Köhler
                (§4.2.3 del informe) necesita la HR medida junto al PM.

Decodifica la trama de 32 bytes, valida el checksum y expone una lectura
estructurada. Todo el parseo es independiente del hardware, así que se desarrolla
y se prueba con tramas simuladas ANTES de tener el sensor físico (ver auto-test).

Formato de la trama (32 bytes, big-endian):
    byte  0-1   : cabecera 0x42 0x4D ("BM")
    byte  2-3   : longitud de trama (= 28)
    byte  4-5   : PM1.0  (CF=1, "standard")        µg/m³
    byte  6-7   : PM2.5  (CF=1)                     µg/m³
    byte  8-9   : PM10   (CF=1)                     µg/m³
    byte 10-11  : PM1.0  (atmosférico/ambiental)    µg/m³
    byte 12-13  : PM2.5  (atmosférico)              µg/m³
    byte 14-15  : PM10   (atmosférico)              µg/m³
    byte 16-17  : partículas > 0.3 µm  por 0.1 L
    byte 18-19  : > 0.5 µm
    byte 20-21  : > 1.0 µm
    byte 22-23  : > 2.5 µm
    byte 24-25  : 5003  -> > 5.0 µm  |  5003T -> TEMPERATURA (int16 con signo, ×10 °C)
    byte 26-27  : 5003  -> > 10  µm  |  5003T -> HUMEDAD relativa (uint16, ×10 %)
    byte 28-29  : reservado (versión / código de error)
    byte 30-31  : checksum = suma de los bytes 0..29

Uso con hardware real (en la Raspberry Pi):
    r = PMS5003Reader(port="/dev/serial0", variante="5003T")
    lectura = r.read()
    print(lectura.pm25_raw, lectura.temp_c, lectura.rh_pct, lectura.checksum_ok)

Requisitos: biblioteca estándar. `pyserial` SOLO se necesita para leer del puerto
real (import diferido); el parseo y las pruebas funcionan sin él.
"""
import io
import time
from dataclasses import dataclass
from typing import Optional

CABECERA = b"\x42\x4d"      # 'B','M'
LONGITUD_TRAMA = 32
LONGITUD_CAMPO = 28         # valor del campo "longitud" (bytes 2-3)

VARIANTES = ("5003", "5003T")


@dataclass
class PMS5003Reading:
    """Lectura decodificada de una trama del PMS5003 / PMS5003T."""
    ts: float                       # epoch (s) de la lectura
    # Concentraciones de masa (µg/m³)
    pm1_0_cf1: int = 0              # CF=1 ("standard", calibración de fábrica)
    pm2_5_cf1: int = 0
    pm10_cf1: int = 0
    pm1_0_atm: int = 0             # atmosférico/ambiental (uso típico exterior)
    pm2_5_atm: int = 0
    pm10_atm: int = 0
    # Conteo de partículas por 0.1 L
    n_0_3: int = 0
    n_0_5: int = 0
    n_1_0: int = 0
    n_2_5: int = 0
    n_5_0: Optional[int] = 0        # None en la variante 5003T (ese campo lleva temperatura)
    n_10: Optional[int] = 0         # None en la variante 5003T (ese campo lleva humedad)
    # Solo PMS5003T: ambiente medido junto al PM (clave para κ-Köhler)
    temp_c: Optional[float] = None
    rh_pct: Optional[float] = None
    checksum_ok: bool = False

    # --- Atajos para la calibración (se usan los valores atmosféricos) ---
    @property
    def pm1_raw(self):
        return self.pm1_0_atm

    @property
    def pm25_raw(self):
        return self.pm2_5_atm

    @property
    def pm10_raw(self):
        return self.pm10_atm


class TramaInvalida(Exception):
    """La trama no tiene el formato esperado (cabecera o longitud incorrecta)."""


def _u16(buf, i):
    return (buf[i] << 8) | buf[i + 1]


def _s16(buf, i):
    """Entero de 16 bits CON signo (para la temperatura del PMS5003T)."""
    v = _u16(buf, i)
    return v - 0x10000 if v & 0x8000 else v


def validar_checksum(buf):
    """True si la suma de los bytes 0..29 coincide con el checksum (bytes 30-31)."""
    calculado = sum(buf[0:30])
    recibido = _u16(buf, 30)
    return calculado == recibido


def parse_frame(buf, ts=None, variante="5003"):
    """
    Decodifica 32 bytes en un PMS5003Reading, según la `variante` ("5003" | "5003T").
    Lanza TramaInvalida si la cabecera o la longitud no son válidas.
    El campo checksum_ok indica si el checksum cuadra (no lanza excepción: una
    trama con checksum malo se decodifica igual pero se marca como inválida, para
    poder enviarla al dead-letter store en vez de descartarla en silencio).
    """
    if variante not in VARIANTES:
        raise ValueError(f"variante {variante!r} desconocida; use una de {VARIANTES}")
    if len(buf) != LONGITUD_TRAMA:
        raise TramaInvalida(f"longitud {len(buf)} != {LONGITUD_TRAMA}")
    if buf[0] != 0x42 or buf[1] != 0x4D:
        raise TramaInvalida("cabecera incorrecta")
    if _u16(buf, 2) != LONGITUD_CAMPO:
        raise TramaInvalida(f"campo longitud = {_u16(buf, 2)} (esperado {LONGITUD_CAMPO})")

    comun = dict(
        ts=ts if ts is not None else time.time(),
        pm1_0_cf1=_u16(buf, 4), pm2_5_cf1=_u16(buf, 6), pm10_cf1=_u16(buf, 8),
        pm1_0_atm=_u16(buf, 10), pm2_5_atm=_u16(buf, 12), pm10_atm=_u16(buf, 14),
        n_0_3=_u16(buf, 16), n_0_5=_u16(buf, 18), n_1_0=_u16(buf, 20), n_2_5=_u16(buf, 22),
        checksum_ok=validar_checksum(buf),
    )

    if variante == "5003T":
        # Los bytes 24-27 llevan temperatura y humedad, no conteos gruesos.
        return PMS5003Reading(
            **comun, n_5_0=None, n_10=None,
            temp_c=_s16(buf, 24) / 10.0, rh_pct=_u16(buf, 26) / 10.0,
        )
    return PMS5003Reading(
        **comun, n_5_0=_u16(buf, 24), n_10=_u16(buf, 26),
        temp_c=None, rh_pct=None,
    )


def build_frame(pm1_cf1=0, pm25_cf1=0, pm10_cf1=0,
                pm1_atm=0, pm25_atm=0, pm10_atm=0,
                n_0_3=0, n_0_5=0, n_1_0=0, n_2_5=0, n_5_0=0, n_10=0,
                temp_c=None, rh_pct=None, variante="5003", checksum_valido=True):
    """
    Construye una trama válida (para pruebas sin hardware) de la `variante` dada.
    En "5003T" los bytes 24-27 se rellenan con temp_c (int16 ×10) y rh_pct (uint16 ×10).
    Si checksum_valido=False, corrompe el checksum a propósito (para probar la
    detección de tramas corruptas).
    """
    if variante not in VARIANTES:
        raise ValueError(f"variante {variante!r} desconocida; use una de {VARIANTES}")
    b = bytearray(32)
    b[0], b[1] = 0x42, 0x4D
    b[2:4] = LONGITUD_CAMPO.to_bytes(2, "big")
    # bytes 4..23: comunes a ambas variantes (6 PM + 4 conteos finos)
    comunes = [pm1_cf1, pm25_cf1, pm10_cf1, pm1_atm, pm25_atm, pm10_atm,
               n_0_3, n_0_5, n_1_0, n_2_5]
    for k, v in enumerate(comunes):
        off = 4 + 2 * k
        b[off:off + 2] = (int(v) & 0xFFFF).to_bytes(2, "big")
    # bytes 24-27: dependen de la variante
    if variante == "5003T":
        t10 = int(round((temp_c if temp_c is not None else 0.0) * 10))
        h10 = int(round((rh_pct if rh_pct is not None else 0.0) * 10))
        b[24:26] = t10.to_bytes(2, "big", signed=True)
        b[26:28] = (h10 & 0xFFFF).to_bytes(2, "big")
    else:
        b[24:26] = (int(n_5_0) & 0xFFFF).to_bytes(2, "big")
        b[26:28] = (int(n_10) & 0xFFFF).to_bytes(2, "big")
    chk = sum(b[0:30])
    if not checksum_valido:
        chk ^= 0x1  # corrompe un bit
    b[30:32] = (chk & 0xFFFF).to_bytes(2, "big")
    return bytes(b)


def read_frame(stream, variante="5003"):
    """
    Lee una trama desde un flujo de bytes (puerto serial o buffer), sincronizando
    a la cabecera 0x42 0x4D. Devuelve un PMS5003Reading o None si no se logró
    sincronizar antes de que se agoten los bytes.

    `stream` solo necesita un método read(n) que devuelva bytes (pyserial y
    io.BytesIO lo cumplen).
    """
    prev = b""
    # Buscar la cabecera byte a byte
    while True:
        b = stream.read(1)
        if not b:
            return None
        if prev == b"\x42" and b == b"\x4d":
            resto = stream.read(30)
            if len(resto) != 30:
                return None
            trama = b"\x42\x4d" + resto
            try:
                return parse_frame(trama, variante=variante)
            except TramaInvalida:
                # cabecera falsa dentro del stream: seguir buscando
                prev = b""
                continue
        prev = b


class PMS5003Reader:
    """
    Lector del PMS5003 / PMS5003T sobre UART real. Envuelve pyserial y lleva la
    cuenta de fallos de checksum consecutivos para el patrón circuit-breaker
    (reiniciar el sensor por hardware tras N fallos seguidos, §4 del informe).
    """

    def __init__(self, port="/dev/serial0", baud=9600, timeout=2.0, variante="5003"):
        import serial  # import diferido: solo se necesita con hardware real
        if variante not in VARIANTES:
            raise ValueError(f"variante {variante!r} desconocida; use una de {VARIANTES}")
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.variante = variante
        self.fallos_consecutivos = 0

    def read(self):
        """Lee una trama. Actualiza el contador de fallos consecutivos."""
        lectura = read_frame(self.ser, variante=self.variante)
        if lectura is None or not lectura.checksum_ok:
            self.fallos_consecutivos += 1
        else:
            self.fallos_consecutivos = 0
        return lectura

    def necesita_reset(self, umbral=5):
        """True si hay que reiniciar el sensor por hardware (circuit-breaker)."""
        return self.fallos_consecutivos >= umbral

    def close(self):
        self.ser.close()


# --------------------------------------------------------------------------
# Auto-test: valida el parseo con tramas simuladas (sin hardware).
# --------------------------------------------------------------------------
def _autotest():
    print(">> Auto-test del parser PMS5003 / PMS5003T (sin hardware)\n")

    # 1) Trama PMS5003 válida -> checksum OK y valores correctos
    t = build_frame(pm1_cf1=12, pm25_cf1=35, pm10_cf1=48,
                    pm1_atm=11, pm25_atm=33, pm10_atm=45,
                    n_0_3=1500, n_2_5=42, n_10=3)
    r = parse_frame(t)
    assert r.checksum_ok, "checksum debería ser válido"
    assert r.pm25_raw == 33 and r.pm10_raw == 45, "valores atmosféricos mal decodificados"
    assert r.pm2_5_cf1 == 35, "valor CF=1 mal decodificado"
    assert r.temp_c is None and r.rh_pct is None, "5003 no debería traer temp/HR"
    print(f"   [OK] 5003: PM2.5={r.pm25_raw} PM10={r.pm10_raw} "
          f"(>2.5µm={r.n_2_5})  checksum_ok={r.checksum_ok}")

    # 2) Trama con checksum corrupto -> se decodifica pero se marca inválida
    tc = build_frame(pm25_atm=99, checksum_valido=False)
    rc = parse_frame(tc)
    assert not rc.checksum_ok, "debería detectar checksum inválido"
    print(f"   [OK] trama corrupta detectada: checksum_ok={rc.checksum_ok} "
          "(iría al dead-letter store)")

    # 3) Sincronización dentro de un stream con basura previa
    basura = b"\x00\xff\x42\x99ruido"          # incluye un 0x42 falso
    stream = io.BytesIO(basura + t + b"\x00\x00")
    r3 = read_frame(stream)
    assert r3 is not None and r3.checksum_ok, "no logró sincronizar a la trama"
    print(f"   [OK] sincronización en stream con basura: PM2.5={r3.pm25_raw}")

    # 4) Circuit-breaker: 5 fallos consecutivos -> necesita reset
    class _R(PMS5003Reader):
        def __init__(self): self.fallos_consecutivos = 0  # sin abrir serial
    rr = _R()
    for _ in range(5):
        rr.fallos_consecutivos += 1
    assert rr.necesita_reset(umbral=5), "debería pedir reset tras 5 fallos"
    print("   [OK] circuit-breaker: pide reset tras 5 fallos consecutivos")

    # 5) PMS5003T: temperatura y humedad se decodifican (incl. temperatura negativa)
    tT = build_frame(pm25_atm=40, pm10_atm=55, temp_c=25.3, rh_pct=62.7,
                     variante="5003T")
    rT = parse_frame(tT, variante="5003T")
    assert rT.checksum_ok, "checksum 5003T inválido"
    assert abs(rT.temp_c - 25.3) < 1e-6, f"temp mal: {rT.temp_c}"
    assert abs(rT.rh_pct - 62.7) < 1e-6, f"HR mal: {rT.rh_pct}"
    assert rT.pm25_raw == 40 and rT.pm10_raw == 55, "PM mal en 5003T"
    assert rT.n_5_0 is None and rT.n_10 is None, "5003T no debería traer >5/>10 µm"
    tNeg = build_frame(temp_c=-4.1, rh_pct=88.0, variante="5003T")
    rNeg = parse_frame(tNeg, variante="5003T")
    assert abs(rNeg.temp_c - (-4.1)) < 1e-6, f"temp negativa mal: {rNeg.temp_c}"
    print(f"   [OK] 5003T: temp={rT.temp_c}°C HR={rT.rh_pct}%  "
          f"(negativa OK: {rNeg.temp_c}°C)\n")

    print(">> Todos los tests pasaron. Listo para conectar al PMS5003/PMS5003T real.")


if __name__ == "__main__":
    _autotest()
