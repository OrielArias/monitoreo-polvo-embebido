# -*- coding: utf-8 -*-
"""
analisis_e6.py
==============
Análisis del ensayo E6 (eventos de pluma) del protocolo v2: contrasta H1, H2 y H3.

    H1  El modelo detecta el polvo visible con recall por frame >= 0,80 a especificidad >= 0,90.
    H2  Cada evento visible que detecta la cámara es seguido por una respuesta del LCS, con un
        retardo medible y estable.
    H3  Una alarma que exige la coincidencia CV + LCS produce menos falsas alarmas que cada
        sensor por separado, sin perder eventos reales.

Convención de registro (corridas lanzadas con --eventos y --meta ensayo=E6):
    Enter vacío  -> "inyeccion": el puff (ventiladores apagados, modo P).
    Corridas sin polvo para los negativos: --meta ensayo=E6 --meta tipo=negativo (sin Enter).

Verdad de terreno (lo que "se ve"): CSV de etiquetas, una fila por puff, llenada mirando los
frames guardados ANTES de mirar la salida del modelo:
    run_id,puff,visible_desde_s,visible_hasta_s
    (segundos desde la inyección; ambos vacíos = el puff no se vio en la imagen).
Genera la plantilla con --plantilla. Sin etiquetas puede usarse --proxy S (visible en
[t_iny, t_iny + S]); el resultado queda marcado como proxy y no contrasta H1 en sentido estricto.

Criterios fijados el 12-dic, ANTES de medir (constantes de abajo):
    Frames:  positivo = dentro del intervalo etiquetado; excluido = MARGEN_S alrededor del
             intervalo y la ventana de los puffs sin etiqueta; negativo = el resto.
    H1:      recall y especificidad por frame con hay_polvo tal como quedó registrado (umbral
             del modelo fijado en el cap. 6), intervalo de Wilson y, además, intervalo por
             bootstrap por grupos (eventos para el recall, bloques de 60 s para la
             especificidad), porque los frames vecinos están correlacionados. AUC con
             confianza_max. El recall a especificidad 0,90 elegido sobre estos mismos datos se
             informa como descriptivo (umbral optimista).
    H2:      por evento visible, t_cv = inicio de la primera racha de K_CONSEC frames positivos;
             t_lcs = primera lectura con PM10 − mediana de la base > umbral (criterio 5 de E1:
             K_SIGMA · max(σ base, σ de E0, resolución)). Retardo = t_lcs − t_cv. También el
             desfase de máxima correlación cruzada entre el área CV y el PM10 (1 Hz).
             Criterio del cap. 9: respuesta en >= 90 % de los eventos y CV del retardo <= 30 %.
    H3:      por evento: detecta la CV, el LCS y la regla conjunta (alarma CV confirmada por el
             LCS entre −PREVIO_S y +RETARDO_MAX_S). Falsas alarmas por hora en los tramos sin
             polvo (corridas tipo=negativo y lo previo al primer puff de cada corrida), con la
             base del LCS móvil (mediana de los BASE_S s previos) y episodios unidos si están a
             menos de REFRACTARIO_S.

Requisitos: numpy, matplotlib.
Uso:
    python analisis_e6.py --autotest
    python analisis_e6.py --db datos_campania.sqlite --run-e0 6 --plantilla etiquetas_e6.csv
    python analisis_e6.py --db datos_campania.sqlite --run-e0 6 --etiquetas etiquetas_e6.csv
    python analisis_e6.py --db datos_campania.sqlite --run-e0 6 --proxy 8
"""
import os
import csv
import json
import sqlite3
import argparse

import numpy as np

from analisis_e1 import (sd_e0, runs_ensayo, _cargar, K_SIGMA, RESOLUCION_PM, K_CONSEC,
                         BASE_S, MIN_BASE, AZUL, NARANJA, TINTA, TINTA2, GRILLA, FONDO, NAN)

AQUI = os.path.dirname(os.path.abspath(__file__))

# Criterios fijados el 12-dic, antes de medir E6.
VENTANA_EVENTO_S = 120.0  # un evento dura desde la inyección hasta 120 s o el siguiente puff
MARGEN_S = 2.0            # frames excluidos alrededor del intervalo visible (borde difuso)
RETARDO_MAX_S = 60.0      # regla conjunta: el LCS confirma hasta 60 s después de la CV
PREVIO_S = 5.0            # ... o hasta 5 s antes (el LCS puede ver primero si la pluma pasa por él)
REFRACTARIO_S = 30.0      # alarmas a menos de 30 s se cuentan como una sola
BLOQUE_NEG_S = 60.0       # bloques de negativos para el bootstrap de la especificidad
ESPEC_OBJ, RECALL_OBJ = 0.90, 0.80
N_BOOT = 2000
Z = 1.959964


# ---------------------------------------------------------------------------- estadística
def wilson(k, n):
    """Intervalo de Wilson al 95 % para una proporción k/n."""
    if n == 0:
        return (NAN, NAN)
    p = k / n
    den = 1 + Z ** 2 / n
    centro = (p + Z ** 2 / (2 * n)) / den
    medio = Z * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n * n)) / den
    return (float(centro - medio), float(centro + medio))


def auc(pos, neg):
    """AUC de Mann–Whitney (empates cuentan 1/2)."""
    if len(pos) == 0 or len(neg) == 0:
        return NAN
    todo = np.concatenate([pos, neg])
    orden = todo.argsort(kind="mergesort")
    rangos = np.empty(len(todo))
    s = todo[orden]
    i = 0
    while i < len(s):                     # rango promedio para los empates
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        rangos[orden[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = rangos[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def recall_a_especificidad(pos, neg, espec):
    """Mayor recall con especificidad >= espec, prediciendo positivo si score >= umbral."""
    mejor = (0.0, NAN)
    for u in np.unique(np.concatenate([pos, neg]))[::-1]:
        if (neg < u).mean() >= espec:
            mejor = max(mejor, (float((pos >= u).mean()), float(u)))
    return mejor


def bootstrap_grupos(acierto, grupos, rng, n=N_BOOT):
    """IC 95 % por percentiles de la media de `acierto`, remuestreando grupos completos."""
    ids = np.unique(grupos)
    if len(ids) < 2:
        return (NAN, NAN)
    por_grupo = [acierto[grupos == g] for g in ids]
    sumas = np.array([a.sum() for a in por_grupo], float)
    tamanos = np.array([len(a) for a in por_grupo], float)
    idx = rng.integers(0, len(ids), size=(n, len(ids)))
    medias = sumas[idx].sum(1) / tamanos[idx].sum(1)
    return (float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5)))


def primera_racha(ts, positivo, k=K_CONSEC):
    """Instante del primer frame de la primera racha de k positivos seguidos (None si no hay)."""
    actual = 0
    for i, v in enumerate(positivo):
        actual = actual + 1 if v else 0
        if actual == k:
            return float(ts[i - k + 1])
    return None


def episodios(t_inicio, refractario=REFRACTARIO_S):
    """Une instantes de alarma separados por menos de `refractario` s; devuelve los inicios."""
    out = []
    for t in sorted(t_inicio):
        if not out or t - ult > refractario:
            out.append(t)
        ult = t
    return out


# ---------------------------------------------------------------------------- datos
def runs_e6(con):
    return runs_ensayo(con, "E6")


def cargar(con, run_id):
    d = _cargar(con, run_id)
    conf = np.array(con.execute("SELECT confianza_max FROM cv_raw WHERE run_id = ? ORDER BY ts",
                                (run_id,)).fetchall(), float).reshape(-1)
    d["conf"] = np.nan_to_num(conf, nan=0.0)
    d["iny"] = [ts for ts, tipo, _ in d["eventos"] if tipo == "inyeccion"]
    d["negativo"] = str(d["meta"].get("tipo", "")).lower() == "negativo"
    return d


def eventos_run(run_id, d):
    out = []
    for i, t in enumerate(d["iny"]):
        sig = d["iny"][i + 1] if i + 1 < len(d["iny"]) else d["fin"]
        out.append(dict(run_id=run_id, puff=i + 1, t_iny=t, t_fin=min(t + VENTANA_EVENTO_S, sig)))
    return out


def leer_etiquetas(ruta):
    """{(run_id, puff): (desde, hasta) o None si no se vio}."""
    et = {}
    with open(ruta, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            a, b = (r.get("visible_desde_s") or "").strip(), (r.get("visible_hasta_s") or "").strip()
            clave = (int(r["run_id"]), int(r["puff"]))
            if a and b:
                a, b = float(a.replace(",", ".")), float(b.replace(",", "."))
                if b < a:
                    raise SystemExit(f"etiqueta {clave}: visible_hasta_s < visible_desde_s")
                et[clave] = (a, b)
            else:
                et[clave] = None
    return et


def etiquetar_frames(d, eventos, etiquetas):
    """Etiqueta por frame: 1 positivo, 0 negativo, -1 excluido."""
    ts = d["cv"][:, 0]
    lab = np.zeros(len(ts), int)
    for e in eventos:
        clave = (e["run_id"], e["puff"])
        if clave not in etiquetas:                       # puff sin etiquetar: se excluye
            lab[(ts >= e["t_iny"]) & (ts < e["t_fin"])] = -1
            continue
        iv = etiquetas[clave]
        if iv is None:                                   # no se vio: sus frames son negativos
            continue
        a, b = e["t_iny"] + iv[0], e["t_iny"] + iv[1]
        lab[(ts >= a - MARGEN_S) & (ts <= b + MARGEN_S)] = -1
        lab[(ts >= a) & (ts <= b)] = 1
    return lab


def tramos_sin_polvo(d):
    """Intervalos donde no hubo polvo: toda la corrida negativa, o lo previo al primer puff."""
    if d["negativo"]:
        return [(d["inicio"], d["fin"])]
    if d["iny"]:
        return [(d["inicio"], d["iny"][0])]
    return []


# ---------------------------------------------------------------------------- LCS
def base_lcs(ts, pm, t0, sd0):
    """Mediana, σ y umbral de la base [t0 − BASE_S, t0) (criterio 5 de E1)."""
    b = pm[(ts >= t0 - BASE_S) & (ts < t0) & ~np.isnan(pm)]
    if len(b) < MIN_BASE:
        return None
    sd = float(np.std(b, ddof=1))
    return float(np.median(b)), K_SIGMA * max(sd, sd0, RESOLUCION_PM)


def t_respuesta_lcs(ts, pm, t0, t1, sd0):
    base = base_lcs(ts, pm, t0, sd0)
    if base is None:
        return None, NAN
    med, umbral = base
    sel = (ts >= t0) & (ts < t1) & (pm - med > umbral)
    return (float(ts[sel][0]) if sel.any() else None), umbral


def alarmas_lcs(ts, pm, a, b, sd0):
    """Instantes en [a, b) en que el PM10 supera su base móvil (mediana de los BASE_S s previos)."""
    out = []
    for t, v in zip(ts, pm):
        if a + BASE_S <= t < b and not np.isnan(v):
            base = base_lcs(ts, pm, t, sd0)
            if base is not None and v - base[0] > base[1]:
                out.append(float(t))
    return episodios(out)


def alarmas_cv(ts, pos, a, b):
    """Inicios de rachas de K_CONSEC frames positivos dentro de [a, b)."""
    sel = (ts >= a) & (ts < b)
    t, p = ts[sel], pos[sel]
    out, actual = [], 0
    for i, v in enumerate(p):
        actual = actual + 1 if v else 0
        if actual == K_CONSEC:
            out.append(float(t[i - K_CONSEC + 1]))
    return episodios(out)


def desfase_xcorr(d, t0, t1):
    """Desfase (s) de máxima correlación entre el área CV y el PM10, ambos a 1 Hz; LCS atrasado > 0."""
    rej = np.arange(np.floor(t0 - 30), np.ceil(t1))
    if len(rej) < 20:
        return NAN
    cv_ts, area = d["cv"][:, 0], np.nan_to_num(d["cv"][:, 2]) * (d["cv"][:, 1] > 0.5)
    a = np.array([area[(cv_ts >= s) & (cv_ts < s + 1)].max(initial=0.0) for s in rej])
    lt, lpm = d["lcs"][:, 0], d["lcs"][:, 2]
    ok = ~np.isnan(lpm)
    if ok.sum() < 10 or a.std() == 0:
        return NAN
    p = np.interp(rej, lt[ok], lpm[ok])
    if p.std() == 0:
        return NAN
    a, p = (a - a.mean()) / a.std(), (p - p.mean()) / p.std()
    mejor, lag_mejor = -np.inf, NAN
    for lag in range(0, int(RETARDO_MAX_S) + 1):
        c = float(np.mean(a[:len(a) - lag] * p[lag:])) if lag < len(a) - 5 else -np.inf
        if c > mejor:
            mejor, lag_mejor = c, float(lag)
    return lag_mejor


# ---------------------------------------------------------------------------- análisis
def analizar(con, runs, e0, etiquetas, proxy):
    rng = np.random.default_rng(0)
    filas, frames, fa = [], [], dict(seg=0.0, cv=0, lcs=0, conj=0)
    for run_id in runs:
        d = cargar(con, run_id)
        evs = eventos_run(run_id, d)
        if proxy is not None:
            etiquetas = dict(etiquetas)
            for e in evs:
                etiquetas.setdefault((run_id, e["puff"]), (0.0, float(proxy)))
        lab = etiquetar_frames(d, evs, etiquetas)
        ts, pos = d["cv"][:, 0], d["cv"][:, 1] > 0.5
        for i in np.flatnonzero(lab >= 0):
            if lab[i] == 1:   # grupo = el puff cuya inyección es la última anterior al frame
                puff = max(e["puff"] for e in evs if e["t_iny"] <= ts[i])
                g = f"ev{run_id}_{puff}"
            else:
                g = f"neg{run_id}_{int((ts[i] - d['inicio']) // BLOQUE_NEG_S)}"
            frames.append((lab[i], pos[i], d["conf"][i], g))

        lt, lpm = d["lcs"][:, 0], d["lcs"][:, 2]
        for e in evs:
            iv = etiquetas.get((run_id, e["puff"]), "sin_etiqueta")
            sel = (ts >= e["t_iny"]) & (ts < e["t_fin"])
            t_cv = primera_racha(ts[sel], pos[sel])
            t_lcs, umbral = t_respuesta_lcs(lt, lpm, e["t_iny"], e["t_fin"], e0["pm10"])
            conj = (t_cv is not None and t_lcs is not None
                    and -PREVIO_S <= t_lcs - t_cv <= RETARDO_MAX_S)
            filas.append(dict(
                run_id=run_id, puff=e["puff"], cantidad=d["meta"].get("cantidad", ""),
                t_iny_s=round(e["t_iny"] - d["inicio"], 1),
                visible="sin_etiqueta" if iv == "sin_etiqueta" else ("no" if iv is None else "si"),
                visible_desde_s=NAN if not isinstance(iv, tuple) else iv[0],
                visible_hasta_s=NAN if not isinstance(iv, tuple) else iv[1],
                cv_detecta=t_cv is not None, lcs_detecta=t_lcs is not None, conjunta_detecta=conj,
                t_cv_s=NAN if t_cv is None else round(t_cv - e["t_iny"], 2),
                t_lcs_s=NAN if t_lcs is None else round(t_lcs - e["t_iny"], 2),
                retardo_s=NAN if (t_cv is None or t_lcs is None) else round(t_lcs - t_cv, 2),
                desfase_xcorr_s=desfase_xcorr(d, e["t_iny"], e["t_fin"]),
                umbral_pm10=umbral))

        for a, b in tramos_sin_polvo(d):
            fa["seg"] += max(0.0, b - a)
            acv = alarmas_cv(ts, pos, a, b)
            alc = alarmas_lcs(lt, lpm, a, b, e0["pm10"])
            fa["cv"] += len(acv)
            fa["lcs"] += len(alc)
            fa["conj"] += sum(any(-PREVIO_S <= tl - tc <= RETARDO_MAX_S for tl in alc) for tc in acv)

    return filas, frames, fa, rng


def resumir(filas, frames, fa, rng, proxy):
    r = dict(proxy=proxy is not None)
    if frames:
        lab = np.array([f[0] for f in frames])
        pred = np.array([f[1] for f in frames], bool)
        conf = np.array([f[2] for f in frames], float)
        grp = np.array([f[3] for f in frames])
        P, N = lab == 1, lab == 0
        tp, tn = int((pred & P).sum()), int((~pred & N).sum())
        r["h1"] = dict(
            frames_pos=int(P.sum()), frames_neg=int(N.sum()),
            eventos_pos=len(np.unique(grp[P])), bloques_neg=len(np.unique(grp[N])),
            recall=tp / P.sum() if P.any() else NAN, recall_wilson=wilson(tp, int(P.sum())),
            recall_boot_eventos=bootstrap_grupos(pred[P].astype(float), grp[P], rng) if P.any() else (NAN, NAN),
            especificidad=tn / N.sum() if N.any() else NAN, espec_wilson=wilson(tn, int(N.sum())),
            espec_boot_bloques=bootstrap_grupos((~pred[N]).astype(float), grp[N], rng) if N.any() else (NAN, NAN),
            auc=auc(conf[P], conf[N]),
            recall_a_espec_090_descriptivo=recall_a_especificidad(conf[P], conf[N], ESPEC_OBJ)[0]
            if P.any() and N.any() else NAN)
        h = r["h1"]
        h["cumple"] = bool(h["recall"] >= RECALL_OBJ and h["especificidad"] >= ESPEC_OBJ)
        h["cumple_con_holgura"] = bool(h["recall_wilson"][0] >= RECALL_OBJ and h["espec_wilson"][0] >= ESPEC_OBJ)

    vis = [f for f in filas if f["visible"] == "si"]
    ret = np.array([f["retardo_s"] for f in vis if not np.isnan(f["retardo_s"])])
    xc = np.array([f["desfase_xcorr_s"] for f in vis if not np.isnan(f["desfase_xcorr_s"])])
    cv_det = [f for f in vis if f["cv_detecta"]]
    r["h2"] = dict(
        eventos_visibles=len(vis), detectados_cv=len(cv_det),
        con_respuesta_lcs=sum(f["lcs_detecta"] for f in cv_det),
        frac_respuesta=(sum(f["lcs_detecta"] for f in cv_det) / len(cv_det)) if cv_det else NAN,
        retardo_mediana_s=float(np.median(ret)) if len(ret) else NAN,
        retardo_p25_s=float(np.percentile(ret, 25)) if len(ret) else NAN,
        retardo_p75_s=float(np.percentile(ret, 75)) if len(ret) else NAN,
        retardo_cv=float(np.std(ret, ddof=1) / np.mean(ret)) if len(ret) > 1 and np.mean(ret) > 0 else NAN,
        xcorr_mediana_s=float(np.median(xc)) if len(xc) else NAN)
    h = r["h2"]
    h["cumple"] = bool(h["frac_respuesta"] >= 0.90 and h["retardo_cv"] <= 0.30)

    horas = fa["seg"] / 3600
    tasa = (lambda k: k / horas if horas > 0 else NAN)
    r["h3"] = dict(
        horas_sin_polvo=horas,
        recall_evento_cv=np.mean([f["cv_detecta"] for f in vis]) if vis else NAN,
        recall_evento_lcs=np.mean([f["lcs_detecta"] for f in vis]) if vis else NAN,
        recall_evento_conjunta=np.mean([f["conjunta_detecta"] for f in vis]) if vis else NAN,
        falsas_alarmas_cv=fa["cv"], falsas_alarmas_lcs=fa["lcs"], falsas_alarmas_conjunta=fa["conj"],
        fa_por_hora_cv=tasa(fa["cv"]), fa_por_hora_lcs=tasa(fa["lcs"]), fa_por_hora_conjunta=tasa(fa["conj"]))
    h = r["h3"]
    h["cumple"] = bool(horas > 0 and h["falsas_alarmas_conjunta"] < min(fa["cv"], fa["lcs"])
                       and h["recall_evento_conjunta"] >= 0.90)
    return r


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def imprimir(r):
    if r["proxy"]:
        print(">> AVISO: etiquetas PROXY (ventana fija tras la inyección); H1 es solo descriptivo.")
    h = r.get("h1")
    if h:
        print(f">> H1 · {h['frames_pos']} frames positivos ({h['eventos_pos']} eventos) y "
              f"{h['frames_neg']} negativos ({h['bloques_neg']} bloques de {BLOQUE_NEG_S:g} s)")
        print(f"   recall {_f(h['recall'])} [Wilson {_f(h['recall_wilson'][0])}–{_f(h['recall_wilson'][1])}; "
              f"bootstrap por evento {_f(h['recall_boot_eventos'][0])}–{_f(h['recall_boot_eventos'][1])}]")
        print(f"   especificidad {_f(h['especificidad'])} [Wilson {_f(h['espec_wilson'][0])}–"
              f"{_f(h['espec_wilson'][1])}; bootstrap por bloque {_f(h['espec_boot_bloques'][0])}–"
              f"{_f(h['espec_boot_bloques'][1])}] · AUC {_f(h['auc'])}")
        print(f"   recall a especificidad 0,90 (umbral elegido aquí, descriptivo): "
              f"{_f(h['recall_a_espec_090_descriptivo'])}")
        print(f"   H1 {'se cumple' if h['cumple'] else 'NO se cumple'}"
              f"{' (con holgura)' if h['cumple_con_holgura'] else ''}")
    h = r["h2"]
    print(f">> H2 · {h['eventos_visibles']} eventos visibles, la CV detecta {h['detectados_cv']}, "
          f"el LCS responde en {h['con_respuesta_lcs']} ({_f(h['frac_respuesta'], 2)})")
    print(f"   retardo LCS - CV: mediana {_f(h['retardo_mediana_s'], 1)} s "
          f"[P25 {_f(h['retardo_p25_s'], 1)}; P75 {_f(h['retardo_p75_s'], 1)}] · "
          f"CV {_f(h['retardo_cv'], 2)} · correlación cruzada {_f(h['xcorr_mediana_s'], 1)} s")
    print(f"   H2 {'se cumple' if h['cumple'] else 'NO se cumple'} (criterio: >= 0,90 y CV <= 0,30)")
    h = r["h3"]
    print(f">> H3 · recall por evento: CV {_f(h['recall_evento_cv'], 2)} · LCS {_f(h['recall_evento_lcs'], 2)} "
          f"· conjunta {_f(h['recall_evento_conjunta'], 2)}")
    print(f"   falsas alarmas en {_f(h['horas_sin_polvo'], 2)} h sin polvo: CV {h['falsas_alarmas_cv']} "
          f"({_f(h['fa_por_hora_cv'], 1)}/h) · LCS {h['falsas_alarmas_lcs']} ({_f(h['fa_por_hora_lcs'], 1)}/h) "
          f"· conjunta {h['falsas_alarmas_conjunta']} ({_f(h['fa_por_hora_conjunta'], 1)}/h)")
    print(f"   H3 {'se cumple' if h['cumple'] else 'NO se cumple'}")


# ---------------------------------------------------------------------------- figuras
def figuras(con, runs, filas, r, salida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "text.color": TINTA, "axes.labelcolor": TINTA, "axes.edgecolor": TINTA2,
        "xtick.color": TINTA2, "ytick.color": TINTA2,
        "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    })
    coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    rutas = []

    def estilo(ax):
        ax.xaxis.set_major_formatter(coma)
        ax.yaxis.set_major_formatter(coma)
        ax.grid(color=GRILLA, lw=0.6)
        ax.set_axisbelow(True)

    # 1. Serie de tiempo por corrida con puffs: PM10 arriba, área CV abajo, intervalo visible sombreado.
    for run_id in runs:
        d = cargar(con, run_id)
        if not d["iny"]:
            continue
        t0 = d["inicio"]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True,
                                     gridspec_kw=dict(height_ratios=(3, 2)))
        a1.plot(d["lcs"][:, 0] - t0, d["lcs"][:, 2], color=NARANJA, lw=1.5)
        a1.set_ylabel("PM10 del LCS [µg/m³]")
        tcv, pos = d["cv"][:, 0] - t0, d["cv"][:, 1] > 0.5
        a2.scatter(tcv[~pos], np.zeros((~pos).sum()), s=3, color=TINTA2, alpha=0.3, lw=0)
        a2.scatter(tcv[pos], np.nan_to_num(d["cv"][pos, 2]), s=10, color=AZUL, lw=0)
        a2.set_ylabel("Área relativa (CV)")
        a2.set_xlabel("Tiempo desde el inicio de la corrida [s]")
        for f in filas:
            if f["run_id"] != run_id:
                continue
            ti = f["t_iny_s"]
            for ax in (a1, a2):
                ax.axvline(ti, color=TINTA, lw=1)
                if f["visible"] == "si":
                    ax.axvspan(ti + f["visible_desde_s"], ti + f["visible_hasta_s"], color=GRILLA, lw=0)
        for ax in (a1, a2):
            estilo(ax)
        a1.legend([Line2D([], [], color=TINTA, lw=1), Patch(color=GRILLA)],
                  ["Inyección (puff)", "Polvo visible (etiqueta)"], loc="upper right", frameon=False, fontsize=8)
        fig.suptitle(f"E6 · corrida {run_id}", fontsize=11, fontweight="bold")
        fig.tight_layout()
        rutas.append(os.path.join(salida, f"e6_run{run_id}.png"))
        fig.savefig(rutas[-1], dpi=150)
        plt.close(fig)

    # 2. Retardo por evento (H2): puntos por evento visible y su mediana.
    vis = [f for f in filas if f["visible"] == "si" and not np.isnan(f["retardo_s"])]
    if vis:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        y = np.arange(len(vis))
        ax.scatter([f["retardo_s"] for f in vis], y, s=22, color=AZUL, lw=0)
        ax.axvline(r["h2"]["retardo_mediana_s"], color=TINTA2, lw=1, ls="--")
        ax.set_yticks([])
        ax.set_xlabel("Retardo de la respuesta del LCS respecto de la CV [s]")
        ax.set_title(f"Eventos visibles con ambas respuestas (n = {len(vis)}); línea: mediana", fontsize=9.5)
        estilo(ax)
        fig.tight_layout()
        rutas.append(os.path.join(salida, "e6_retardos.png"))
        fig.savefig(rutas[-1], dpi=150)
        plt.close(fig)
    return rutas


# ---------------------------------------------------------------------------- plantilla
def plantilla(con, runs, ruta):
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "puff", "t_iny_desde_inicio_s", "primer_frame_tras_inyeccion",
                    "visible_desde_s", "visible_hasta_s"])
        n = 0
        for run_id in runs:
            d = cargar(con, run_id)
            rutas = con.execute("SELECT ts, frame_path FROM cv_raw WHERE run_id = ? ORDER BY ts",
                                (run_id,)).fetchall()
            for e in eventos_run(run_id, d):
                frame = next((p for t, p in rutas if t >= e["t_iny"] and p), "")
                w.writerow([run_id, e["puff"], round(e["t_iny"] - d["inicio"], 1), frame, "", ""])
                n += 1
    print(f">> Plantilla con {n} puffs en {ruta}. Mirar los frames de cada puff ANTES de correr el "
          "análisis y anotar desde/hasta (s desde la inyección); vacío = no se vio.")


# ---------------------------------------------------------------------------- autotest
def _autotest():
    import tempfile
    from almacenamiento import abrir_db, crear_run

    rng = np.random.default_rng(1)
    con = abrir_db(":memory:")
    T0 = 1.8e9

    rid0 = crear_run(con, "real", {"ensayo": "E0"})
    pm = np.maximum(0, np.round(5 + rng.normal(0, 0.4, 1800)))
    con.executemany("INSERT INTO lcs_raw (run_id, ts, pm25_raw, pm10_raw, checksum_ok) VALUES (?, ?, ?, ?, 1)",
                    [(rid0, T0 + t, v / 2, v) for t, v in enumerate(pm)])

    # Corrida E6: 6 puffs cada 150 s desde t = 120. Visible 1–8 s tras la inyección (CV positiva),
    # el LCS sube desde 12 s (retardo ≈ 11 s). El puff 6 es débil: ni CV ni LCS lo ven.
    rid = crear_run(con, "real", {"ensayo": "E6", "cantidad": "pizca_x4"})
    dur = 120 + 6 * 150
    con.execute("UPDATE runs SET inicio = ?, fin = ? WHERE run_id = ?", (T0, T0 + dur, rid))
    iny = [120 + 150 * k for k in range(6)]
    for t in range(dur):
        v = 5 + int(rng.integers(0, 2))
        for k, ti in enumerate(iny[:5]):
            if ti + 12 <= t < ti + 100:
                v += 60 * np.exp(-(t - ti - 12) / 25)
        con.execute("INSERT INTO lcs_raw (run_id, ts, pm25_raw, pm10_raw, checksum_ok) VALUES (?, ?, ?, ?, 1)",
                    (rid, T0 + t, v / 2, v))
    for k in range(2 * dur):
        t = k / 2
        positivo = any(ti + 1 <= t <= ti + 8 for ti in iny[:5])
        conf = 0.6 if positivo else 0.02
        con.execute("INSERT INTO cv_raw (run_id, ts, hay_polvo, area_relativa, confianza_max, frame_path) "
                    "VALUES (?, ?, ?, ?, ?, ?)", (rid, T0 + t, int(positivo), 0.1 if positivo else 0.0, conf,
                                                  f"f_{k:05d}.jpg"))
    con.executemany("INSERT INTO eventos VALUES (?, ?, ?, ?)", [(rid, T0 + ti, "inyeccion", "") for ti in iny])

    # Corrida negativa de 30 min: una falsa racha de la CV (t = 600 s), un salto del LCS (t = 1200 s)
    # y una coincidencia de ambos (t = 1500 s): CV 1, LCS 1 y conjunta 1 de más que la otra... ver asserts.
    rn = crear_run(con, "real", {"ensayo": "E6", "tipo": "negativo"})
    con.execute("UPDATE runs SET inicio = ?, fin = ? WHERE run_id = ?", (T0 + 5000, T0 + 6800, rn))
    for t in range(1800):
        v = 5 + int(rng.integers(0, 2)) + (40 if 1200 <= t < 1210 or 1505 <= t < 1515 else 0)
        con.execute("INSERT INTO lcs_raw (run_id, ts, pm25_raw, pm10_raw, checksum_ok) VALUES (?, ?, ?, ?, 1)",
                    (rn, T0 + 5000 + t, v / 2, v))
    for k in range(3600):
        t = k / 2
        positivo = 600 <= t < 603 or 1500 <= t < 1503
        con.execute("INSERT INTO cv_raw (run_id, ts, hay_polvo, area_relativa, confianza_max) VALUES (?, ?, ?, ?, ?)",
                    (rn, T0 + 5000 + t, int(positivo), 0.05 if positivo else 0.0, 0.3 if positivo else 0.01))

    assert runs_e6(con) == [rid, rn]
    e0 = sd_e0(con, rid0)
    ruta = os.path.join(tempfile.mkdtemp(prefix="e6_autotest_"), "etiquetas.csv")
    plantilla(con, [rid, rn], ruta)
    with open(ruta, newline="", encoding="utf-8") as fh:
        filas_pl = list(csv.DictReader(fh))
    assert len(filas_pl) == 6 and filas_pl[0]["primer_frame_tras_inyeccion"] == "f_00240.jpg"
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "puff", "visible_desde_s", "visible_hasta_s"])
        for k in range(1, 6):
            w.writerow([rid, k, "1", "8"])
        w.writerow([rid, 6, "", ""])                    # el puff débil no se vio
    et = leer_etiquetas(ruta)
    assert et[(rid, 6)] is None and et[(rid, 1)] == (1.0, 8.0)

    filas, frames, fa, rng2 = analizar(con, [rid, rn], e0, et, None)
    r = resumir(filas, frames, fa, rng2, None)
    imprimir(r)
    h1, h2, h3 = r["h1"], r["h2"], r["h3"]
    assert h1["eventos_pos"] == 5 and h1["frames_pos"] == 5 * 15 and h1["recall"] == 1.0
    assert 0.99 < h1["especificidad"] < 1.0 and h1["auc"] > 0.99 and h1["cumple"]
    assert h2["eventos_visibles"] == 5 and h2["con_respuesta_lcs"] == 5
    assert 10.5 <= h2["retardo_mediana_s"] <= 11.5 and h2["retardo_cv"] < 0.1 and h2["cumple"]
    assert abs(h2["xcorr_mediana_s"] - 11) <= 2
    assert h3["falsas_alarmas_cv"] == 2 and h3["falsas_alarmas_lcs"] == 2 and h3["falsas_alarmas_conjunta"] == 1
    assert h3["recall_evento_conjunta"] == 1.0 and h3["cumple"]
    assert [f["visible"] for f in filas if f["run_id"] == rid][-1] == "no"
    assert all(np.isnan(x) for x in wilson(0, 0))
    lo, hi = wilson(8, 10)
    assert abs(lo - 0.4902) < 1e-3 and abs(hi - 0.9433) < 1e-3
    assert auc(np.array([1.0, 2.0]), np.array([0.0, 1.0])) == 0.875
    assert episodios([0, 10, 50, 100]) == [0, 50, 100]
    assert primera_racha(np.arange(6.0), [0, 1, 1, 0, 1, 1]) is None
    rutas = figuras(con, [rid, rn], filas, r, os.path.dirname(ruta))
    print(">> Figuras de prueba:", *rutas, sep="\n   ")
    print(">> Autotest OK")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="base de datos SQLite de la campaña")
    ap.add_argument("--runs", type=int, nargs="+", help="run_id a analizar (por defecto: los de ensayo=E6)")
    ap.add_argument("--run-e0", type=int, help="run_id del E0: fija el límite de detección del LCS")
    ap.add_argument("--etiquetas", help="CSV run_id,puff,visible_desde_s,visible_hasta_s")
    ap.add_argument("--proxy", type=float, help="sin etiquetas: visible en [t_iny, t_iny + PROXY] s")
    ap.add_argument("--plantilla", help="escribe la plantilla de etiquetas y termina")
    ap.add_argument("--salida", default=os.path.join(os.path.dirname(AQUI), "resultados_E6"))
    ap.add_argument("--autotest", action="store_true", help="verifica el análisis con datos sintéticos")
    args = ap.parse_args()
    if args.autotest:
        _autotest()
        return
    if not args.db:
        ap.error("falta --db (o usa --autotest)")
    con = sqlite3.connect(args.db)
    runs = args.runs or runs_e6(con)
    if not runs:
        raise SystemExit("no hay runs con ensayo=E6 en la base de datos (usa --runs)")
    if args.plantilla:
        plantilla(con, runs, args.plantilla)
        return
    if args.run_e0 is None:
        ap.error(f"falta --run-e0. Runs E0 en la base: {runs_ensayo(con, 'E0') or 'ninguno'}")
    if not args.etiquetas and args.proxy is None:
        ap.error("falta --etiquetas (o --proxy S, solo descriptivo)")
    e0 = sd_e0(con, args.run_e0)
    et = leer_etiquetas(args.etiquetas) if args.etiquetas else {}
    filas, frames, fa, rng = analizar(con, runs, e0, et, args.proxy)
    if not filas:
        raise SystemExit(f"runs {runs}: sin inyecciones (¿se lanzaron con --eventos?)")
    r = resumir(filas, frames, fa, rng, args.proxy)
    imprimir(r)
    os.makedirs(args.salida, exist_ok=True)
    with open(os.path.join(args.salida, "e6_eventos.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    with open(os.path.join(args.salida, "e6_resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(r, fh, ensure_ascii=False, indent=2, default=float)
    print(f">> Tablas en {args.salida}")
    for ruta in figuras(con, runs, filas, r, args.salida):
        print(f">> Gráfico en {ruta}")


if __name__ == "__main__":
    main()
