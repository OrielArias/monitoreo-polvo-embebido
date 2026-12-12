# -*- coding: utf-8 -*-
"""
almacenamiento.py
=================
Persistencia en SQLite (modo WAL) de la campaña de medición. Dueño ÚNICO del
esquema: nombres de tablas, columnas y el aplanado de cada contrato a una fila.

Reglas de diseño:
    1. La base de datos NUNCA se borra. Cada ejecución crea un `run` nuevo con
       sus metadatos; un reinicio accidental no destruye lo ya medido.
    2. Se guardan los CRUDOS por modalidad (`lcs_raw` a 1 Hz, `cv_raw` por
       frame) además del registro fusionado (`mediciones`). La calibración y la
       fusión pueden rehacerse fuera de línea a partir de los crudos.
    3. `runs.meta_json` guarda las condiciones del ensayo (masa inyectada,
       voltaje del ventilador, etc.) -> trazabilidad de "una variable a la vez".

Tablas:
    runs        (run_id, inicio, fin, modo, meta_json)
    lcs_raw     (run_id + todos los campos del sensor, crudos y calibrados)
    cv_raw      (run_id + CVDetection completo, incl. ruta del frame guardado)
    mediciones  (run_id + UnifiedRecord.to_row())
    eventos     (run_id, ts, tipo, nota): marcas manuales del operador (inyecciones)

Requisitos: biblioteca estándar.
"""
import json
import sqlite3
import time

COLUMNAS_LCS = ("run_id", "ts", "pm1_raw", "pm25_raw", "pm10_raw",
                "pm1_cf1", "pm25_cf1", "pm10_cf1",
                "n_0_3", "n_0_5", "n_1_0", "n_2_5", "n_5_0", "n_10",
                "temp_c", "rh_pct", "checksum_ok",
                "pm25_cal", "pm10_cal", "calibration_method",
                "temp_ext_c", "rh_ext_pct")

COLUMNAS_CV = ("run_id", "ts", "hay_polvo", "area_relativa", "n_boxes",
               "confianza_max", "inference_ms", "frame_path")

COLUMNAS_EVENTOS = ("run_id", "ts", "tipo", "nota")

# Orden = (run_id,) + UnifiedRecord.to_row()
COLUMNAS_MEDICIONES = ("run_id", "ts_lcs", "pm25_cal", "pm10_cal", "temp_c", "rh_pct",
                       "hay_polvo", "area_relativa", "confianza_max",
                       "nivel_alerta", "desfase_sync_s", "calibration_method")

_ESQUEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    inicio REAL NOT NULL, fin REAL, modo TEXT NOT NULL, meta_json TEXT
);
CREATE TABLE IF NOT EXISTS lcs_raw (
    run_id INTEGER, ts REAL, pm1_raw REAL, pm25_raw REAL, pm10_raw REAL,
    pm1_cf1 INTEGER, pm25_cf1 INTEGER, pm10_cf1 INTEGER,
    n_0_3 INTEGER, n_0_5 INTEGER, n_1_0 INTEGER, n_2_5 INTEGER, n_5_0 INTEGER, n_10 INTEGER,
    temp_c REAL, rh_pct REAL, checksum_ok INTEGER,
    pm25_cal REAL, pm10_cal REAL, calibration_method TEXT,
    temp_ext_c REAL, rh_ext_pct REAL
);
CREATE TABLE IF NOT EXISTS cv_raw (
    run_id INTEGER, ts REAL, hay_polvo INTEGER, area_relativa REAL, n_boxes INTEGER,
    confianza_max REAL, inference_ms REAL, frame_path TEXT
);
CREATE TABLE IF NOT EXISTS mediciones (
    run_id INTEGER, ts_lcs REAL, pm25_cal REAL, pm10_cal REAL, temp_c REAL, rh_pct REAL,
    hay_polvo INTEGER, area_relativa REAL, confianza_max REAL,
    nivel_alerta TEXT, desfase_sync_s REAL, calibration_method TEXT
);
CREATE TABLE IF NOT EXISTS eventos (
    run_id INTEGER, ts REAL, tipo TEXT, nota TEXT
);
CREATE INDEX IF NOT EXISTS ix_lcs_run_ts ON lcs_raw(run_id, ts);
CREATE INDEX IF NOT EXISTS ix_cv_run_ts ON cv_raw(run_id, ts);
"""


# Columnas agregadas después de la versión inicial del esquema. Una base de datos
# creada antes las recibe con ALTER TABLE al abrirse (sus filas antiguas quedan en NULL).
_COLUMNAS_NUEVAS = {
    "lcs_raw": (("temp_ext_c", "REAL"), ("rh_ext_pct", "REAL")),   # SHT31, 01-oct-2026
}


def _migrar(con):
    for tabla, columnas in _COLUMNAS_NUEVAS.items():
        existentes = {fila[1] for fila in con.execute(f"PRAGMA table_info({tabla})")}
        for nombre, tipo in columnas:
            if nombre not in existentes:
                con.execute(f"ALTER TABLE {tabla} ADD COLUMN {nombre} {tipo}")


def abrir_db(path):
    """Abre (o crea) la base de datos en modo WAL. Nunca borra datos existentes."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA busy_timeout=5000;")
    con.executescript(_ESQUEMA)
    _migrar(con)
    con.commit()
    return con


def crear_run(con, modo, meta=None):
    """Registra el inicio de una ejecución y devuelve su run_id."""
    cur = con.execute("INSERT INTO runs (inicio, modo, meta_json) VALUES (?, ?, ?)",
                      (time.time(), modo, json.dumps(meta or {}, ensure_ascii=False)))
    con.commit()
    return cur.lastrowid


def marcar_inicio(con, run_id):
    """Fija el inicio real del run: el instante en que todos los procesos quedaron listos."""
    con.execute("UPDATE runs SET inicio = ? WHERE run_id = ?", (time.time(), run_id))
    con.commit()


def cerrar_run(con, run_id):
    con.execute("UPDATE runs SET fin = ? WHERE run_id = ?", (time.time(), run_id))
    con.commit()


def fila_lcs(run_id, r):
    """RawLCSReading -> fila de `lcs_raw` (orden de COLUMNAS_LCS)."""
    n = tuple(r.conteos) if r.conteos else (None,) * 6
    return (run_id, r.ts, r.pm1_raw, r.pm25_raw, r.pm10_raw,
            r.pm1_cf1, r.pm25_cf1, r.pm10_cf1, *n,
            r.temp_c, r.rh_pct, int(r.checksum_ok),
            r.pm25_cal, r.pm10_cal, r.calibration_method,
            r.temp_ext_c, r.rh_ext_pct)


def fila_cv(run_id, d):
    """CVDetection -> fila de `cv_raw` (orden de COLUMNAS_CV)."""
    return (run_id, d.ts, int(d.hay_polvo), d.area_relativa, d.n_boxes,
            d.confianza_max, d.inference_ms, d.frame_path)


def fila_evento(run_id, ev):
    """Evento -> fila de `eventos` (orden de COLUMNAS_EVENTOS)."""
    return (run_id, ev.ts, ev.tipo, ev.nota)


def fila_medicion(run_id, rec):
    """UnifiedRecord -> fila de `mediciones` (orden de COLUMNAS_MEDICIONES)."""
    return (run_id,) + rec.to_row()


def _insert_sql(tabla, columnas):
    return f"INSERT INTO {tabla} ({', '.join(columnas)}) VALUES ({', '.join('?' * len(columnas))})"


SQL_LCS = _insert_sql("lcs_raw", COLUMNAS_LCS)
SQL_CV = _insert_sql("cv_raw", COLUMNAS_CV)
SQL_MEDICIONES = _insert_sql("mediciones", COLUMNAS_MEDICIONES)
SQL_EVENTOS = _insert_sql("eventos", COLUMNAS_EVENTOS)


def escribir_lote(con, filas_lcs, filas_cv, filas_med, filas_ev=()):
    """Escribe un lote de todas las tablas en UNA transacción."""
    with con:
        if filas_lcs:
            con.executemany(SQL_LCS, filas_lcs)
        if filas_cv:
            con.executemany(SQL_CV, filas_cv)
        if filas_med:
            con.executemany(SQL_MEDICIONES, filas_med)
        if filas_ev:
            con.executemany(SQL_EVENTOS, filas_ev)
