# -*- coding: utf-8 -*-
"""
sht_reader.py
=============
Lectura por I2C de los sensores de temperatura y humedad Sensirion de las
familias SHT3x (SHT30/31/35) y SHT4x (SHT40/41/45).

Para qué: el PMS5003T mide T y HR DENTRO de su carcasa, donde se calienta por su
propia electrónica, así que su HR probablemente está sesgada (más seca). El SHT,
ubicado junto a la entrada de aire del PMS en la cámara de polvo, mide el aire de
la cámara y permite:
    (a) validar cruzadamente la T y la HR del PMS5003T (ensayo E0), y
    (b) alimentar la corrección κ-Köhler con una HR más confiable.

Protocolo (datasheets SHT3x-DIS y SHT4x):
    Común a ambas familias:
    - Dirección I2C 0x44 (la más común en módulos).
    - Respuesta de 6 bytes:  T_MSB T_LSB CRC  HR_MSB HR_LSB CRC
    - CRC-8: polinomio 0x31, valor inicial 0xFF (ejemplo del datasheet: CRC(0xBEEF) = 0x92).
    - Temperatura: T [°C] = -45 + 175·S_T/65535
    Diferencias:
                     SHT3x                          SHT4x
    medir            0x24 0x00 (alta repetibilidad)  0xFD (alta precisión)
    conversión       ≤ 15,5 ms                       ≤ 8,3 ms
    reinicio         0x30 0xA2                       0x94
    humedad          HR = 100·S_HR/65535             HR = -6 + 125·S_HR/65535 (acotada a 0–100)
    - A 1 Hz o menos, el autocalentamiento del sensor es despreciable.
    - Las variantes de una familia (p. ej. SHT40/41/45) no se distinguen por
      software: usan el mismo protocolo y difieren solo en precisión.

Conexión a la Raspberry Pi: VIN -> 3,3 V (pin 1), GND (pin 9), SDA (pin 3), SCL (pin 5).
Activar I2C con `sudo raspi-config` -> Interface Options -> I2C. Verificar con `i2cdetect -y 1`.

Todo el parseo es independiente del hardware y se prueba con tramas simuladas
(ver auto-test). `smbus2` solo se necesita en la Pi (import diferido).
"""
import time
from dataclasses import dataclass
from typing import Optional

DIRECCION_POR_DEFECTO = 0x44
FAMILIAS = ("sht3x", "sht4x")
_COMANDOS = {
    "sht3x": dict(medir=(0x24, 0x00), reinicio=(0x30, 0xA2), t_conversion_s=0.016),
    "sht4x": dict(medir=(0xFD,), reinicio=(0x94,), t_conversion_s=0.010),
}


@dataclass
class SHTReading:
    """Lectura del SHT. Si el CRC falla, temp_c y rh_pct quedan en None."""
    ts: float
    temp_c: Optional[float]
    rh_pct: Optional[float]
    crc_ok: bool


def _validar_familia(familia):
    if familia not in FAMILIAS:
        raise ValueError(f"familia {familia!r} desconocida; use una de {FAMILIAS}")


def crc8(datos):
    """CRC-8 de Sensirion: polinomio 0x31, valor inicial 0xFF, sin reflexión."""
    crc = 0xFF
    for b in datos:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def convertir(s_t, s_hr, familia):
    """Valores crudos de 16 bits -> (°C, % HR) según la familia."""
    temp = -45.0 + 175.0 * s_t / 65535.0
    if familia == "sht3x":
        hr = 100.0 * s_hr / 65535.0
    else:                                            # SHT4x: puede salirse de 0–100; se acota
        hr = min(max(-6.0 + 125.0 * s_hr / 65535.0, 0.0), 100.0)
    return temp, hr


def parse_medicion(buf, ts=None, familia="sht4x"):
    """Decodifica los 6 bytes de una medición. Un CRC malo no lanza excepción: se marca."""
    _validar_familia(familia)
    if len(buf) != 6:
        raise ValueError(f"se esperaban 6 bytes, llegaron {len(buf)}")
    ts = ts if ts is not None else time.time()
    if crc8(buf[0:2]) != buf[2] or crc8(buf[3:5]) != buf[5]:
        return SHTReading(ts, None, None, False)
    temp, hr = convertir((buf[0] << 8) | buf[1], (buf[3] << 8) | buf[4], familia)
    return SHTReading(ts, temp, hr, True)


def build_medicion(temp_c, rh_pct, crc_valido=True, familia="sht4x"):
    """Construye una respuesta válida del sensor (para pruebas sin hardware)."""
    _validar_familia(familia)
    s_t = min(max(round((temp_c + 45.0) * 65535.0 / 175.0), 0), 65535)
    if familia == "sht3x":
        s_hr = rh_pct * 65535.0 / 100.0
    else:
        s_hr = (rh_pct + 6.0) * 65535.0 / 125.0
    s_hr = min(max(round(s_hr), 0), 65535)
    t = [s_t >> 8, s_t & 0xFF]
    h = [s_hr >> 8, s_hr & 0xFF]
    crc_t = crc8(t) ^ (0 if crc_valido else 0x01)    # corrompe un bit si se pide
    return bytes(t + [crc_t] + h + [crc8(h)])


class SHTReader:
    """
    Lector de un SHT3x o SHT4x sobre I2C real. Lleva la cuenta de fallos
    consecutivos (CRC malo o bus sin respuesta), igual que el lector del PMS5003.
    """

    def __init__(self, bus=1, direccion=DIRECCION_POR_DEFECTO, familia="sht4x"):
        from smbus2 import SMBus, i2c_msg   # import diferido: solo en la Pi
        _validar_familia(familia)
        self._i2c_msg = i2c_msg
        self.bus = SMBus(bus)
        self.direccion = direccion
        self.familia = familia
        self._cmd = _COMANDOS[familia]
        self.fallos_consecutivos = 0
        self._escribir(self._cmd["reinicio"])
        time.sleep(0.002)

    def _escribir(self, cmd):
        self.bus.i2c_rdwr(self._i2c_msg.write(self.direccion, list(cmd)))

    def read(self):
        """Dispara una medición y la lee (~10–16 ms)."""
        try:
            self._escribir(self._cmd["medir"])
            time.sleep(self._cmd["t_conversion_s"])
            msg = self._i2c_msg.read(self.direccion, 6)
            self.bus.i2c_rdwr(msg)
            lectura = parse_medicion(bytes(list(msg)), familia=self.familia)
        except OSError:                      # sin respuesta (NACK) o bus desconectado
            lectura = SHTReading(time.time(), None, None, False)
        self.fallos_consecutivos = 0 if lectura.crc_ok else self.fallos_consecutivos + 1
        return lectura

    def close(self):
        self.bus.close()


# --------------------------------------------------------------------------
# Auto-test: CRC, conversión de ambas familias y tramas corruptas (sin hardware).
# --------------------------------------------------------------------------
def _autotest():
    print(">> Auto-test del lector SHT3x / SHT4x (sin hardware)\n")

    # 1) Ejemplo del datasheet: CRC(0xBEEF) = 0x92 (común a ambas familias)
    assert crc8([0xBE, 0xEF]) == 0x92, f"CRC mal: {crc8([0xBE, 0xEF]):#x}"
    print("   [OK] CRC-8 coincide con el ejemplo del datasheet (0xBEEF -> 0x92)")

    for familia in FAMILIAS:
        # 2) Ida y vuelta dentro de la resolución del sensor
        r = parse_medicion(build_medicion(23.5, 45.2, familia=familia), familia=familia)
        assert r.crc_ok and abs(r.temp_c - 23.5) < 0.003 and abs(r.rh_pct - 45.2) < 0.003, r
        # 3) Extremos del rango
        for t, h in ((-40.0, 0.0), (125.0, 100.0)):
            r = parse_medicion(build_medicion(t, h, familia=familia), familia=familia)
            assert r.crc_ok and abs(r.temp_c - t) < 0.003 and abs(r.rh_pct - h) < 0.003, (familia, r)
        print(f"   [OK] {familia}: 23,5 °C / 45,2 % ida y vuelta; extremos -40 °C/0 % y 125 °C/100 %")

    # 4) La fórmula de humedad SÍ difiere entre familias: el mismo valor crudo da otra HR
    crudo = build_medicion(20.0, 50.0, familia="sht3x")
    hr3 = parse_medicion(crudo, familia="sht3x").rh_pct
    hr4 = parse_medicion(crudo, familia="sht4x").rh_pct
    assert abs(hr3 - 50.0) < 0.003 and abs(hr4 - 56.5) < 0.01, (hr3, hr4)
    print(f"   [OK] misma trama, distinta familia: SHT3x {hr3:.1f} % vs SHT4x {hr4:.1f} % "
          "(por eso la familia se declara explícitamente)")

    # 5) SHT4x: valores crudos fuera de 0–100 % se acotan
    bajo = bytes([0x66, 0x66, crc8([0x66, 0x66]), 0x00, 0x00, crc8([0x00, 0x00])])
    assert parse_medicion(bajo, familia="sht4x").rh_pct == 0.0
    print("   [OK] SHT4x: humedad cruda bajo 0 % se acota a 0 % (según datasheet)")

    # 6) Trama corrupta -> se marca, no se inventan valores
    r = parse_medicion(build_medicion(20.0, 50.0, crc_valido=False), familia="sht4x")
    assert not r.crc_ok and r.temp_c is None and r.rh_pct is None
    print("   [OK] CRC corrupto detectado: valores en None (no se registra un dato falso)")

    # 7) Comandos por familia y contador de fallos con un bus que no responde
    enviados = []

    class _BusMudo:
        def i2c_rdwr(self, *msgs):
            raise OSError("NACK")

    class _R(SHTReader):
        def __init__(self, familia):
            from types import SimpleNamespace
            self._i2c_msg = SimpleNamespace(write=lambda d, cmd: enviados.append(tuple(cmd)),
                                            read=lambda *a: None)
            self.bus, self.direccion, self.familia = _BusMudo(), 0x44, familia
            self._cmd, self.fallos_consecutivos = _COMANDOS[familia], 0

    rr = _R("sht4x")
    for _ in range(3):
        lec = rr.read()
    assert rr.fallos_consecutivos == 3 and not lec.crc_ok and enviados[0] == (0xFD,)
    print("   [OK] SHT4x usa el comando 0xFD; sensor desconectado: no se cae, cuenta 3 fallos\n")

    print(">> Todos los tests pasaron. Listo para conectar el SHT3x / SHT4x.")


if __name__ == "__main__":
    _autotest()
