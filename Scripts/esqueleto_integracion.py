# -*- coding: utf-8 -*-
"""
esqueleto_integracion.py
========================
ARQUITECTURA MULTIPROCESO del sistema (Cap. 5 y 6 del informe). Cada módulo
(LCS y CV) puede correr SIMULADO o REAL de forma independiente, así que la
plomería completa se desarrolla y prueba antes de tener el hardware.

Reproduce el pipeline de la Figura 6.1:

    [Proceso LCS] --RawLCSReading--> [Cola LCS] --.
                                                   >--> [Proceso Integrador] --> SQLite (WAL)
    [Proceso CV ] --CVDetection----> [Cola CV ] --'         (sync ±1.5 s,
                                                              umbrales de alerta)

Patrones implementados:
    - 3 procesos independientes (multiprocessing), sin GIL compartido.
    - Colas acotadas con política drop-oldest (nunca bloquean al productor).
    - Sincronización temporal por timestamp con ventana ±1.5 s (buffer deque).
    - Escritor único a SQLite en modo WAL, con escritura por lotes.
    - Persistencia de CRUDOS por modalidad + registro fusionado; la base de datos
      nunca se borra y cada ejecución queda como un `run` con sus metadatos
      (ver almacenamiento.py).
    - Calibración en línea con una sola fuente de verdad (ver calibrator.py).
    - Niveles de alerta NORMAL / MEDIO / CRÍTICO (umbrales del informe).
    - Apagado limpio (Ctrl+C o duración fija) con flush final.

Requisitos: biblioteca estándar + numpy. En modo real: pyserial (LCS),
picamera2 u opencv (cámara), ultralytics (modelo), PIL (carpeta de imágenes).

Uso:
    python esqueleto_integracion.py                              # todo simulado, 8 s
    python esqueleto_integracion.py --calibracion modelo_rf_sintetico.pkl
    # CV real en el PC con una secuencia de imágenes, sin modelo (valida la plomería):
    python esqueleto_integracion.py --cv real --fuente carpeta:RUTA --modelo nulo
    # En la Raspberry Pi, todo real:
    python esqueleto_integracion.py --modo real --puerto /dev/ttyUSB0 --fuente picam \\
        --modelo best_ncnn_model --meta masa_mg=50 --meta ventilador_v=3.5
"""
import os
import sys
import json
import time
import queue
import argparse
import threading
import multiprocessing as mp
from collections import deque

from contracts import RawLCSReading, CVDetection, UnifiedRecord, Evento   # contratos compartidos
from calibrator import Calibrator
from cv_postproc import CONF_POR_DEFECTO
from almacenamiento import (abrir_db, crear_run, marcar_inicio, cerrar_run, escribir_lote, fila_evento,
                            fila_lcs, fila_cv, fila_medicion)

# ---------------------------------------------------------------- Configuración
LCS_HZ = 1.0            # cadencia del sensor LCS
CV_FPS = 5.0            # cadencia de la cámara/inferencia
Q_MAXSIZE = 20          # tamaño máximo de las colas (backpressure)
SYNC_WINDOW_S = 1.5     # ventana de emparejamiento temporal (±)
MARGEN_LATENCIA_S = 1.0 # espera extra: una imagen llega ~0,5 s después de capturada (inferencia)
CV_BUFFER_MAX = 60      # detecciones CV recientes en el integrador
CV_PURGE_S = 6.0        # descartar CV más antiguas que esto (> 2·ventana + margen)
BATCH_SIZE = 50         # escribir a SQLite cada N filas...
BATCH_TIME_S = 2.0      # ...o cada N segundos, lo que ocurra primero
AQUI = os.path.dirname(os.path.abspath(__file__))

# Parámetros del modo REAL (hardware). Se pueden sobreescribir por CLI.
PUERTO_LCS = "/dev/serial0"     # UART de la Pi (o /dev/ttyUSB0 con el adaptador USB)
VARIANTE_LCS = "5003T"          # sensor comprado: PMS5003T (entrega temp/HR)
SHT_FAMILIA = "sht4x"           # sensor T/HR externo comprado: SHT45 (familia SHT4x)
MODELO_CV = "polvo_yolov8n_A_ncnn_model"  # modelo final exportado (CV/modelo_final); "nulo" = sin modelo
FUENTE_CV = "picam"             # picam | usb:N | video:ruta | carpeta:ruta
IMG_SZ = 640
CADA_N_FRAMES = 10              # con --guardar-frames, guarda 1 de cada N frames
DEFAULT_TEMP_C = 25.0           # respaldo si el sensor no entrega temperatura (PMS5003 sin T)
DEFAULT_RH_PCT = 50.0           # respaldo de HR


# ------------------------------------------------------------- Utilidad de colas
def put_drop_oldest(q, item):
    """Empuja item; si la cola está llena, descarta el MÁS ANTIGUO (drop-oldest)."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()          # descarta el más viejo
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


# ------------------------------------------------------------ Arranque coordinado
def _listo_y_esperar(listo, iniciar, stop_event):
    """
    Avisa que el proceso terminó de inicializarse (sensor abierto, modelo cargado,
    cámara ajustada) y espera la orden de inicio común. Así ninguna modalidad
    registra antes que las otras y la corrida no pierde sus primeros segundos.
    Devuelve False si se pidió detener antes de empezar.
    """
    if listo is not None:
        listo.set()
    if iniciar is None:
        return True
    while not iniciar.wait(0.2):
        if stop_event.is_set():
            return False
    return True


# ---------------------------------------------------------- Procesos SIMULADOS
def proceso_lcs(q_lcs, stop_event, ruta_calibracion=None, listo=None, iniciar=None):
    """Simula lecturas del PMS5003 a 1 Hz (random walk de concentración)."""
    import random
    calib = Calibrator.cargar(ruta_calibracion)
    if not _listo_y_esperar(listo, iniciar, stop_event):
        return
    conc = 40.0
    period = 1.0 / LCS_HZ
    while not stop_event.is_set():
        t0 = time.time()
        conc = max(0.0, conc + 0.3 * (50 - conc) + random.gauss(0, 20))  # revierte a ~50
        if random.random() < 0.08:                        # picos esporádicos de faena
            conc += random.uniform(100, 300)
        pm25 = conc * random.uniform(0.9, 1.1)
        pm10 = conc * random.uniform(1.1, 1.4)
        pm1 = conc * random.uniform(0.5, 0.7)
        temp = random.uniform(12, 30)
        rh = random.uniform(20, 85)
        # SHT externo simulado: el PMS5003T se autocalienta, así que mide más caliente y
        # más seco que el aire de la cámara (sesgo plausible, a medir en el ensayo E0)
        temp_ext = temp - random.uniform(1.0, 3.0)
        rh_ext = min(100.0, rh + random.uniform(3.0, 7.0))
        pm25_cal, pm10_cal, metodo = calib.calibrar(pm1, pm25, pm10, temp_ext, rh_ext)
        r = RawLCSReading(time.time(), pm1, pm25, pm10, temp, rh,
                          checksum_ok=(random.random() > 0.02),
                          pm25_cal=pm25_cal, pm10_cal=pm10_cal,
                          calibration_method=metodo,
                          temp_ext_c=temp_ext, rh_ext_pct=rh_ext)
        if r.checksum_ok:                                 # dead-letter: descartar corruptas
            put_drop_oldest(q_lcs, r)
        dt = period - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)


def proceso_cv(q_cv, stop_event, listo=None, iniciar=None):
    """Simula detecciones de YOLOv8n a ~5 fps."""
    import random
    if not _listo_y_esperar(listo, iniciar, stop_event):
        return
    period = 1.0 / CV_FPS
    while not stop_event.is_set():
        t0 = time.time()
        area = max(0.0, min(1.0, random.gauss(0.15, 0.18)))
        hay = area > 0.02
        det = CVDetection(time.time(), hay_polvo=hay, area_relativa=area,
                          n_boxes=(random.randint(1, 4) if hay else 0),
                          confianza_max=(random.uniform(0.4, 0.95) if hay else 0.0),
                          inference_ms=random.uniform(60, 120))
        put_drop_oldest(q_cv, det)
        dt = period - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)


# ------------------------------------------------- Procesos REALES (hardware)
def proceso_lcs_real(q_lcs, stop_event, port=PUERTO_LCS, variante=VARIANTE_LCS,
                     ruta_calibracion=None, baud=9600, usar_sht=True,
                     sht_familia=SHT_FAMILIA, sht_direccion=0x44, listo=None, iniciar=None):
    """
    Lectura REAL del PMS5003T por UART (+ sensor SHT3x/SHT4x por I2C). Produce el
    MISMO RawLCSReading que la versión simulada, con los crudos completos (CF=1 y
    conteos) para poder recalibrar fuera de línea.

    Temperatura y humedad: se guardan SIEMPRE las dos fuentes (PMS5003T interno y
    SHT externo) para la validación cruzada. La corrección por humedad usa el SHT
    (aire de la cámara) cuando su lectura es válida; si no, la del PMS5003T.
    Si el SHT no está o falla, la adquisición del PMS sigue sin interrupción.
    """
    from lcs_reader import PMS5003Reader
    calib = Calibrator.cargar(ruta_calibracion)
    reader = PMS5003Reader(port=port, baud=baud, variante=variante)
    sht = None
    if usar_sht:
        try:
            from sht_reader import SHTReader
            sht = SHTReader(bus=1, direccion=sht_direccion, familia=sht_familia)
        except (OSError, ImportError) as e:
            print(f"   [aviso] sensor {sht_familia} no disponible ({e}); se usa la T/HR del PMS5003T")
    try:
        if not _listo_y_esperar(listo, iniciar, stop_event):
            return
        while not stop_event.is_set():
            lectura = reader.read()
            if lectura is None:
                if reader.necesita_reset():
                    # Aquí iría el reset por hardware (pin SET del PMS); se
                    # reinicia el contador para no quedar en bucle.
                    reader.fallos_consecutivos = 0
                continue
            if not lectura.checksum_ok:
                continue                       # trama corrupta -> dead-letter (descartar)
            temp = lectura.temp_c if lectura.temp_c is not None else DEFAULT_TEMP_C
            rh = lectura.rh_pct if lectura.rh_pct is not None else DEFAULT_RH_PCT
            ext = sht.read() if sht else None
            ext_ok = ext is not None and ext.crc_ok
            pm25_cal, pm10_cal, metodo = calib.calibrar(
                lectura.pm1_raw, lectura.pm25_raw, lectura.pm10_raw,
                ext.temp_c if ext_ok else temp, ext.rh_pct if ext_ok else rh)
            r = RawLCSReading(time.time(), lectura.pm1_raw, lectura.pm25_raw,
                              lectura.pm10_raw, temp, rh, checksum_ok=True,
                              pm25_cal=pm25_cal, pm10_cal=pm10_cal,
                              calibration_method=metodo,
                              pm1_cf1=lectura.pm1_0_cf1, pm25_cf1=lectura.pm2_5_cf1,
                              pm10_cf1=lectura.pm10_cf1,
                              conteos=(lectura.n_0_3, lectura.n_0_5, lectura.n_1_0,
                                       lectura.n_2_5, lectura.n_5_0, lectura.n_10),
                              temp_ext_c=ext.temp_c if ext_ok else None,
                              rh_ext_pct=ext.rh_pct if ext_ok else None)
            put_drop_oldest(q_lcs, r)
    finally:
        reader.close()
        if sht:
            sht.close()


def proceso_cv_real(q_cv, stop_event, modelo=MODELO_CV, fuente=FUENTE_CV,
                    conf=CONF_POR_DEFECTO, imgsz=IMG_SZ, fps=CV_FPS,
                    dir_frames=None, cada_n=CADA_N_FRAMES, archivo_camara=None,
                    listo=None, iniciar=None):
    """
    Captura REAL + inferencia. La fuente de frames (Picamera2, webcam, video o
    carpeta de imágenes) y el detector (YOLO o nulo) son intercambiables.
    El timestamp es el de CAPTURA, no el de fin de inferencia. Limita la
    cadencia a `fps` (fenómeno lento: ahorra CPU/calor en la Pi).
    Con `dir_frames`, guarda 1 de cada `cada_n` frames (dataset propio).
    Con la cámara CSI, `archivo_camara` fija exposición, ganancia y balance de
    blancos para todas las corridas (ver fuentes_video.Picamera2Source).
    """
    from fuentes_video import crear_fuente, guardar_frame
    from cv_postproc import crear_detector
    detector = crear_detector(modelo, imgsz)
    src = crear_fuente(fuente, archivo_parametros=archivo_camara)
    period = 1.0 / fps if fps > 0 else 0.0
    k = 0
    try:
        # Calentamiento: la PRIMERA inferencia es varias veces más lenta (el motor
        # prepara el modelo). Se hace antes de avisar "listo" y se descarta, para que
        # la corrida no parta con un hueco de varios segundos sin imágenes.
        ok, frame = src.leer()
        if ok:
            detector.detectar(frame, conf=conf)
        if not _listo_y_esperar(listo, iniciar, stop_event):
            return
        while not stop_event.is_set():
            t0 = time.time()
            ok, frame = src.leer()
            if not ok:
                if src.finita:
                    break                      # se agotó el video/carpeta
                time.sleep(0.05)
                continue
            det = detector.detectar(frame, conf=conf, ts=time.time())
            if dir_frames and k % cada_n == 0:
                ruta = os.path.join(dir_frames, f"{int(det.ts * 1000)}.jpg")
                guardar_frame(frame, ruta)
                det.frame_path = ruta
            k += 1
            put_drop_oldest(q_cv, det)
            dt = period - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)
    finally:
        src.cerrar()


# ------------------------------------------------------------ Nivel de alerta
def nivel_alerta(pm25_cal, area_relativa):
    """Umbrales del informe (§5.5.3). Evalúa CRÍTICO primero."""
    if pm25_cal > 150 or area_relativa > 0.50:
        return "CRITICO"
    if pm25_cal >= 50 or area_relativa > 0.20:
        return "MEDIO"
    return "NORMAL"


# ------------------------------------------------------- Proceso Integrador
def proceso_integrador(q_lcs, q_cv, q_ev, stop_event, listo, path, stats, modo, meta,
                       iniciar=None):
    """
    Único escritor de la base de datos. Persiste los crudos de cada modalidad y
    los eventos marcados por el operador, sincroniza LCS+CV, evalúa alertas y
    guarda el registro fusionado. Activa `listo` cuando la corrida ya existe en
    la base de datos; con arranque coordinado (`iniciar`), el inicio del run se
    fija cuando TODOS los procesos quedaron listos.
    """
    con = abrir_db(path)
    run_id = crear_run(con, modo, meta)
    stats["run_id"] = run_id
    if not _listo_y_esperar(listo, iniciar, stop_event):
        cerrar_run(con, run_id)
        con.close()
        return
    if iniciar is not None:
        marcar_inicio(con, run_id)
    buffer_cv = deque(maxlen=CV_BUFFER_MAX)
    lote_lcs, lote_cv, lote_med, lote_ev = [], [], [], []
    last_flush = time.time()
    n_lcs = n_cv = n_sin_par = n_ev = 0
    alertas = {"NORMAL": 0, "MEDIO": 0, "CRITICO": 0}

    def flush():
        nonlocal last_flush
        escribir_lote(con, lote_lcs, lote_cv, lote_med, lote_ev)
        lote_lcs.clear(); lote_cv.clear(); lote_med.clear(); lote_ev.clear()
        last_flush = time.time()

    def drenar_eventos():
        nonlocal n_ev
        while True:
            try:
                ev = q_ev.get_nowait()
            except queue.Empty:
                break
            lote_ev.append(fila_evento(run_id, ev))
            n_ev += 1

    def drenar_cv():
        nonlocal n_cv
        while True:
            try:
                det = q_cv.get_nowait()
            except queue.Empty:
                break
            buffer_cv.append(det)
            lote_cv.append(fila_cv(run_id, det))       # crudo CV: TODOS los frames
            n_cv += 1

    def emparejar(lcs):
        """Busca la detección CV de menor desfase dentro de la ventana."""
        mejor, mejor_dt = None, SYNC_WINDOW_S
        ahora = time.time()
        # purga las CV muy antiguas
        while buffer_cv and (ahora - buffer_cv[0].ts) > CV_PURGE_S:
            buffer_cv.popleft()
        for det in buffer_cv:
            dt = abs(det.ts - lcs.ts)
            if dt <= mejor_dt:
                mejor, mejor_dt = det, dt
        return mejor, (mejor_dt if mejor else None)

    def lote_lleno():
        return (len(lote_lcs) + len(lote_cv) + len(lote_med) + len(lote_ev) >= BATCH_SIZE or
                (time.time() - last_flush) > BATCH_TIME_S)

    def procesar_pendientes(forzar=False):
        """
        Empareja cada lectura LCS recién cuando ya pudieron llegar TODAS las
        imágenes de su ventana (±SYNC_WINDOW_S), incluidas las capturadas después
        de la lectura, que llegan con el retardo de la inferencia (§5.5.2: la
        lectura espera en un buffer). `forzar` empareja lo que quede al cerrar.
        """
        nonlocal n_sin_par
        while pendientes and (forzar or
                              time.time() >= pendientes[0].ts + SYNC_WINDOW_S + MARGEN_LATENCIA_S):
            lcs = pendientes.popleft()
            det, desfase = emparejar(lcs)
            if det is None:
                n_sin_par += 1
            area = det.area_relativa if det else 0.0
            nivel = nivel_alerta(lcs.pm25_cal, area)
            alertas[nivel] += 1
            registro = UnifiedRecord(lcs=lcs, cv=det, nivel_alerta=nivel,
                                     desfase_sync_s=(desfase if desfase is not None else -1.0))
            lote_med.append(fila_medicion(run_id, registro))

    pendientes = deque()
    corriendo = True
    while corriendo:
        drenar_cv()
        drenar_eventos()
        try:
            lcs = q_lcs.get(timeout=0.2)
            lote_lcs.append(fila_lcs(run_id, lcs))     # crudo LCS: se guarda al llegar
            n_lcs += 1
            pendientes.append(lcs)                     # se empareja cuando su ventana está completa
        except queue.Empty:
            if stop_event.is_set():
                corriendo = False
        procesar_pendientes()
        if lote_lleno():
            flush()

    drenar_cv()
    drenar_eventos()
    procesar_pendientes(forzar=True)
    flush()
    cerrar_run(con, run_id)
    con.close()
    stats["run_id"] = run_id
    stats["lcs"] = n_lcs
    stats["cv"] = n_cv
    stats["eventos"] = n_ev
    stats["sin_par_cv"] = n_sin_par
    stats["alertas"] = dict(alertas)


# ---------------------------------------------------------- Marcador de eventos
def lector_eventos(q_ev, stop_event):
    """
    Lee la terminal durante la corrida (hilo del proceso principal):
        Enter vacío      -> evento "inyeccion" con el instante exacto
        texto + Enter    -> evento "nota" con ese texto
        "fin" + Enter    -> termina la corrida antes de tiempo
    """
    for linea in sys.stdin:
        ts = time.time()                         # instante de la tecla, antes de procesar
        texto = linea.strip()
        if texto.lower() == "fin":
            stop_event.set()
            break
        ev = Evento(ts, "nota", texto) if texto else Evento(ts, "inyeccion")
        q_ev.put(ev)
        print(f"   [evento] {ev.tipo}{': ' + ev.nota if ev.nota else ''}  ({time.strftime('%H:%M:%S')})")
        if stop_event.is_set():
            break


# --------------------------------------------------------------------- main
def _parse_meta(pares):
    """['masa_mg=50', 'nota=x'] -> {'masa_mg': 50.0, 'nota': 'x'}"""
    meta = {}
    for p in pares:
        k, _, v = p.partition("=")
        try:
            meta[k.strip()] = float(v)
        except ValueError:
            meta[k.strip()] = v.strip()
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segundos", type=float, default=8.0, help="duración de la corrida")
    ap.add_argument("--modo", choices=("sim", "real"), default="sim",
                    help="atajo: fija --lcs y --cv al mismo valor")
    ap.add_argument("--lcs", choices=("sim", "real"), help="LCS simulado o real")
    ap.add_argument("--cv", choices=("sim", "real"), help="CV simulado o real")
    ap.add_argument("--puerto", default=PUERTO_LCS, help="puerto serial del LCS")
    ap.add_argument("--variante", choices=("5003", "5003T"), default=VARIANTE_LCS)
    ap.add_argument("--sin-sht", action="store_true",
                    help="no leer el sensor T/HR externo (por defecto se lee en modo real)")
    ap.add_argument("--sht-familia", choices=("sht3x", "sht4x"), default=SHT_FAMILIA,
                    help="familia del sensor T/HR externo: sht3x (SHT30/31/35) o sht4x (SHT40/41/45)")
    ap.add_argument("--sht-direccion", type=lambda s: int(s, 0), default=0x44,
                    help="dirección I2C del sensor T/HR (normalmente 0x44)")
    ap.add_argument("--calibracion", default=None,
                    help="modelo de calibración .pkl (sin él: 'sin_calibrar')")
    ap.add_argument("--modelo", default=MODELO_CV, help="pesos YOLO/NCNN, o 'nulo'")
    ap.add_argument("--fuente", default=FUENTE_CV,
                    help="picam | usb:N | video:ruta | carpeta:ruta")
    ap.add_argument("--conf", type=float, default=CONF_POR_DEFECTO, help="umbral de confianza CV")
    ap.add_argument("--fps", type=float, default=CV_FPS, help="cadencia máxima del CV real")
    ap.add_argument("--guardar-frames", default=None,
                    help="carpeta donde guardar 1 de cada N frames (dataset propio)")
    ap.add_argument("--cada-n-frames", type=int, default=CADA_N_FRAMES)
    ap.add_argument("--camara-params", default=os.path.join(AQUI, "camara_params.json"),
                    help="parámetros fijos de la cámara CSI (si no existe, se crea en la 1ª corrida)")
    ap.add_argument("--eventos", action="store_true",
                    help="marcar eventos desde la terminal (Enter = inyección, texto = nota, 'fin')")
    ap.add_argument("--db", default=None, help="ruta de la base de datos SQLite")
    ap.add_argument("--meta", action="append", default=[],
                    help="condición del ensayo clave=valor (repetible)")
    args = ap.parse_args()

    modo_lcs = args.lcs or args.modo
    modo_cv = args.cv or args.modo
    modo = f"lcs={modo_lcs},cv={modo_cv}"
    todo_sim = modo_lcs == "sim" and modo_cv == "sim"
    db_path = args.db or os.path.join(AQUI, "datos_sim.sqlite" if todo_sim
                                      else "datos_campania.sqlite")

    dir_frames = None
    if args.guardar_frames and modo_cv == "real":
        dir_frames = os.path.join(args.guardar_frames, time.strftime("frames_%Y%m%d_%H%M%S"))
        os.makedirs(dir_frames, exist_ok=True)

    meta = _parse_meta(args.meta)
    meta.update({"calibracion": args.calibracion, "conf": args.conf})
    if modo_lcs == "real":
        meta.update({"puerto": args.puerto, "variante": args.variante,
                     "sht": None if args.sin_sht else args.sht_familia})
    if modo_cv == "real":
        meta.update({"modelo": args.modelo, "fuente": args.fuente, "fps": args.fps,
                     "dir_frames": dir_frames})
        if args.fuente == "picam":
            meta["camara_params"] = args.camara_params
            if os.path.exists(args.camara_params):        # trazabilidad: valores usados
                with open(args.camara_params, encoding="utf-8") as fh:
                    meta["camara"] = json.load(fh)

    q_lcs = mp.Queue(maxsize=Q_MAXSIZE)
    q_cv = mp.Queue(maxsize=Q_MAXSIZE)
    q_ev = mp.Queue()
    stop_event = mp.Event()
    iniciar = mp.Event()                         # orden de partida común
    listos = {"integrador": mp.Event(), "LCS": mp.Event(), "CV": mp.Event()}
    manager = mp.Manager()
    stats = manager.dict()

    if modo_lcs == "real":
        p_lcs = mp.Process(target=proceso_lcs_real, name="LCS",
                           args=(q_lcs, stop_event, args.puerto, args.variante, args.calibracion),
                           kwargs=dict(usar_sht=not args.sin_sht,
                                       sht_familia=args.sht_familia,
                                       sht_direccion=args.sht_direccion,
                                       listo=listos["LCS"], iniciar=iniciar))
    else:
        p_lcs = mp.Process(target=proceso_lcs, name="LCS",
                           args=(q_lcs, stop_event, args.calibracion),
                           kwargs=dict(listo=listos["LCS"], iniciar=iniciar))
    if modo_cv == "real":
        p_cv = mp.Process(target=proceso_cv_real, name="CV",
                          args=(q_cv, stop_event, args.modelo, args.fuente, args.conf,
                                IMG_SZ, args.fps, dir_frames, args.cada_n_frames,
                                args.camara_params),
                          kwargs=dict(listo=listos["CV"], iniciar=iniciar))
    else:
        p_cv = mp.Process(target=proceso_cv, name="CV", args=(q_cv, stop_event),
                          kwargs=dict(listo=listos["CV"], iniciar=iniciar))

    procesos = [p_lcs, p_cv,
                mp.Process(target=proceso_integrador, name="Integrador",
                           args=(q_lcs, q_cv, q_ev, stop_event, listos["integrador"],
                                 db_path, stats, modo, meta),
                           kwargs=dict(iniciar=iniciar))]
    print(f">> Iniciando 3 procesos [{modo}] por {args.segundos:.0f} s...")
    for p in procesos:
        p.start()

    try:
        # Arranque coordinado: se espera a que el sensor esté abierto, el modelo
        # cargado, la cámara ajustada y el run creado. Recién ahí corre el tiempo,
        # se aceptan eventos y los procesos empiezan a producir datos.
        limite = time.time() + 180
        while (not all(e.is_set() for e in listos.values()) and time.time() < limite
               and all(p.is_alive() for p in procesos)):
            time.sleep(0.2)
        faltan = [n for n, e in listos.items() if not e.is_set()]
        if faltan:
            print(f">> [error] no quedaron listos: {', '.join(faltan)}. "
                  "Revisa el mensaje de error que aparece arriba. Se cancela la corrida.")
            stop_event.set()
        else:
            iniciar.set()
            print(">> Registrando.")
            if args.eventos:
                print(">> Marcador de eventos: Enter = inyección | texto + Enter = nota | 'fin' = terminar")
                threading.Thread(target=lector_eventos, args=(q_ev, stop_event), daemon=True).start()
            fin = time.time() + args.segundos
            while time.time() < fin and not stop_event.is_set():
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n>> Interrumpido por el usuario.")
    finally:
        stop_event.set()
        for p in procesos:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

    print("\n=============== RESUMEN DE LA CORRIDA ===============")
    print(f"  Run                            : {stats.get('run_id', '?')}  [{modo}]")
    print(f"  Lecturas LCS crudas guardadas  : {stats.get('lcs', 0)}")
    print(f"  Detecciones CV crudas guardadas: {stats.get('cv', 0)}")
    print(f"  Eventos marcados               : {stats.get('eventos', 0)}")
    print(f"  LCS sin par CV en la ventana   : {stats.get('sin_par_cv', 0)}")
    print(f"  Alertas                        : {stats.get('alertas', {})}")
    print(f"  Base de datos                  : {db_path}")
    if dir_frames:
        print(f"  Frames guardados en            : {dir_frames}")
    print("====================================================")


if __name__ == "__main__":
    mp.freeze_support()   # necesario en Windows (start method 'spawn')
    main()
