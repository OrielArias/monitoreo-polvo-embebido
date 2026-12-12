# -*- coding: utf-8 -*-
"""
analisis_e1.py
==============
Análisis del ensayo E1 (visibilidad) del protocolo v2: ¿desde qué nivel de polvo lo ve la
cámara? Decide el alcance de la validación CV (mezclado vs solo plumas).

Convención de registro (corrida lanzada con --eventos):
    Enter vacío        -> "inyeccion": el puff, con ventiladores apagados (fase P)
    "mezcla" + Enter   -> se encienden los ventiladores: empieza la fase M (estado mezclado)
    La cantidad del puff va en --meta cantidad=pizca_x2 (una corrida por nivel, purga entre
    corridas). Si hay varios puffs en un run, la línea base de los siguientes es el estado
    previo, no aire limpio (queda como aviso).

Por cada puff, con criterios fijados ANTES de medir (constantes de abajo):
    Línea base     [t_iny − BASE_S, t_iny)
    Fase P         [t_iny, t_mezcla)  — o hasta el siguiente puff / fin del run si no se marcó "mezcla"
    Fase M final   los últimos MEZCLA_FINAL_S s de [t_mezcla, siguiente puff / fin del run)
    LCS (PM2,5 y PM10 crudos): mediana y σ de la base, pico en P (Δ sobre la base) y su retardo,
        nivel mezclado (Δ de la mediana de M final). "Medible" si Δ > K_SIGMA · max(σ local,
        σ de E0, resolución): el mayor entre la base local y el límite de detección de E0
        (criterio 5C, fijado el 09-nov). σ de E0 sale del run E0 del mismo día, sin sus
        primeros DESCARTE_MIN min (el mismo descarte del análisis T/HR).
    CV: fracción de frames con polvo, racha máxima de frames positivos seguidos y área máxima.
        "si" si la racha llega a K_CONSEC frames; "ambiguo" si la línea base también la tiene.

La regla del protocolo (§4, E1) se informa, no se aplica sola: si el polvo mezclado no es
detectado en ningún nivel medible por el LCS, la validación CV se hace solo con plumas (E6).

Límites: los frames vecinos están correlacionados (~2 fps), así que las fracciones son
descriptivas y no llevan intervalo de confianza. El umbral de confianza de la CV NO se ajusta
con E1: se usa `hay_polvo` tal como quedó registrado.

Requisitos: numpy, matplotlib.
Uso:
    python analisis_e1.py --db datos_campania.sqlite --run-e0 6              # todos los runs E1
    python analisis_e1.py --db datos_campania.sqlite --run-e0 6 --runs 7 8 9
    python analisis_e1.py --db datos_campania.sqlite --run-e0 6 --inspeccion inspeccion_e1.csv
    python analisis_e1.py --autotest                              # verifica con datos sintéticos
El CSV de inspección tiene columnas run_id,puff,visible (si/no), llenadas mirando los frames.
"""
import os
import csv
import json
import sqlite3
import argparse

import numpy as np

from validacion_cruzada_th import DESCARTE_MIN   # estabilización de E0: una sola fuente de verdad

AQUI = os.path.dirname(os.path.abspath(__file__))

# Criterios fijados antes de medir: no se ajustan mirando los datos de E1.
BASE_S = 60.0            # línea base: los 60 s previos a cada inyección
MEZCLA_FINAL_S = 60.0    # estado mezclado: los últimos 60 s de la fase M
MIN_BASE = 10            # lecturas LCS mínimas para estimar la base
K_SIGMA = 3.0            # LCS medible: Δ > 3 σ de la base (mismo criterio que el límite de detección de E0)
RESOLUCION_PM = 1.0      # el PMS5003 entrega enteros en µg/m³: σ de la base no se toma menor que esto
K_CONSEC = 3             # CV detecta: >= 3 frames positivos seguidos (~1,5 s a 2 fps)
MARCA_MEZCLA = "mezcla"  # nota que marca el encendido de los ventiladores

# Paleta del proyecto: naranja = LCS, azul = CV.
AZUL, NARANJA = "#2a78d6", "#eb6834"
TINTA, TINTA2, GRILLA, FONDO = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
NAN = float("nan")


def racha_max(b):
    """Largo de la racha más larga de valores verdaderos consecutivos."""
    mejor = actual = 0
    for v in b:
        actual = actual + 1 if v else 0
        mejor = max(mejor, actual)
    return mejor


def segmentar(eventos, inicio, fin):
    """
    eventos: lista ordenada de (ts, tipo, nota). Devuelve un dict por inyección con t_iny,
    t_mezcla (None si no se marcó) y t_fin (siguiente inyección o fin del run).
    """
    iny = [ts for ts, tipo, _ in eventos if tipo == "inyeccion"]
    mez = [ts for ts, tipo, nota in eventos
           if tipo == "nota" and (nota or "").strip().lower() == MARCA_MEZCLA]
    puffs = []
    for i, t in enumerate(iny):
        t_fin = iny[i + 1] if i + 1 < len(iny) else fin
        t_mez = next((m for m in mez if t < m < t_fin), None)
        puffs.append(dict(puff=i + 1, t_iny=t, t_mezcla=t_mez, t_fin=t_fin))
    return puffs


def _en(ts, ventana):
    return (ts >= ventana[0]) & (ts < ventana[1])


def metricas_lcs(ts, pm, t_iny, base, p, m, sd_e0):
    """
    Base (mediana, σ), pico en P y nivel mezclado en M; Δ respecto de la mediana de la base.
    Umbral de "medible" = K_SIGMA · max(σ local, sd_e0, resolución) (criterio 5C).
    """
    r = dict(base=NAN, sd_base=NAN, umbral=NAN, pico=NAN, t_pico=NAN, medible_P=False,
             mezcla=NAN, medible_M=False)
    ok = ~np.isnan(pm)
    b = pm[_en(ts, base) & ok]
    if len(b) < MIN_BASE:
        return r
    r["base"], r["sd_base"] = float(np.median(b)), float(np.std(b, ddof=1))
    umbral = r["umbral"] = K_SIGMA * max(r["sd_base"], sd_e0, RESOLUCION_PM)
    sel = _en(ts, p) & ok
    if sel.any():
        i = int(np.argmax(pm[sel]))
        r["pico"] = float(pm[sel][i] - r["base"])
        r["t_pico"] = float(ts[sel][i] - t_iny)
        r["medible_P"] = bool(r["pico"] > umbral)
    if m is not None:
        v = pm[_en(ts, m) & ok]
        if len(v):
            r["mezcla"] = float(np.median(v) - r["base"])
            r["medible_M"] = bool(r["mezcla"] > umbral)
    return r


def metricas_cv(ts, hay, area, ventana):
    if ventana is None:
        return dict(n=0, frac=NAN, racha=0, area_max=NAN)
    sel = _en(ts, ventana)
    h = hay[sel] > 0.5
    return dict(n=int(sel.sum()), frac=float(h.mean()) if sel.any() else NAN, racha=racha_max(h),
                area_max=float(np.nan_to_num(area[sel]).max()) if sel.any() else NAN)


def veredicto(ventana, base):
    if ventana["n"] == 0:
        return "sin_datos"
    if ventana["racha"] < K_CONSEC:
        return "no"
    return "ambiguo" if base["racha"] >= K_CONSEC else "si"


def runs_ensayo(con, ensayo):
    return [r for r, meta in con.execute("SELECT run_id, meta_json FROM runs ORDER BY run_id")
            if json.loads(meta or "{}").get("ensayo") == ensayo]


def runs_e1(con):
    return runs_ensayo(con, "E1")


def sd_e0(con, run_id):
    """
    σ de PM2,5 y PM10 en el run E0 (cámara limpia y cerrada), sin los primeros DESCARTE_MIN
    min contados desde la primera lectura, igual que validacion_cruzada_th.py.
    K_SIGMA · σ es el límite de detección de E0.
    """
    fila = con.execute("SELECT meta_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if fila is None or json.loads(fila[0] or "{}").get("ensayo") != "E0":
        raise SystemExit(f"run {run_id}: no es un run con ensayo=E0 "
                         f"(runs E0 en la base: {runs_ensayo(con, 'E0') or 'ninguno'})")
    x = np.array(con.execute("SELECT ts, pm25_raw, pm10_raw FROM lcs_raw WHERE run_id = ? "
                             "AND checksum_ok = 1 ORDER BY ts", (run_id,)).fetchall(), float).reshape(-1, 3)
    if len(x):
        x = x[x[:, 0] >= x[0, 0] + DESCARTE_MIN * 60]
    if len(x) < MIN_BASE:
        raise SystemExit(f"run E0 {run_id}: menos de {MIN_BASE} lecturas tras descartar "
                         f"{DESCARTE_MIN:g} min; E0 debe durar ~30 min")
    return {"pm25": float(np.nanstd(x[:, 1], ddof=1)), "pm10": float(np.nanstd(x[:, 2], ddof=1)),
            "n": len(x)}


def _cargar(con, run_id):
    fila = con.execute("SELECT inicio, fin, meta_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if fila is None:
        raise SystemExit(f"run {run_id}: no existe")
    inicio, fin, meta = fila
    lcs = np.array(con.execute("SELECT ts, pm25_raw, pm10_raw FROM lcs_raw WHERE run_id = ? "
                               "AND checksum_ok = 1 ORDER BY ts", (run_id,)).fetchall(), float).reshape(-1, 3)
    cv = np.array(con.execute("SELECT ts, hay_polvo, area_relativa FROM cv_raw WHERE run_id = ? "
                              "ORDER BY ts", (run_id,)).fetchall(), float).reshape(-1, 3)
    eventos = con.execute("SELECT ts, tipo, nota FROM eventos WHERE run_id = ? ORDER BY ts",
                          (run_id,)).fetchall()
    if fin is None:   # corrida interrumpida: se usa el último dato registrado
        fin = max([inicio] + [float(x[-1, 0]) for x in (lcs, cv) if len(x)])
    return dict(inicio=inicio, fin=fin, meta=json.loads(meta or "{}"), lcs=lcs, cv=cv, eventos=eventos)


def analizar_run(con, run_id, e0):
    """Una fila por puff del run (dict plano, listo para CSV). e0: salida de sd_e0()."""
    d = _cargar(con, run_id)
    filas = []
    for s in segmentar(d["eventos"], d["inicio"], d["fin"]):
        base = (s["t_iny"] - BASE_S, s["t_iny"])
        p = (s["t_iny"], s["t_mezcla"] or s["t_fin"])
        m = None if s["t_mezcla"] is None else (max(s["t_mezcla"], s["t_fin"] - MEZCLA_FINAL_S), s["t_fin"])
        avisos = []
        if base[0] < d["inicio"]:
            avisos.append("base_corta")
        if s["puff"] > 1:
            avisos.append("base_tras_puff")
        if m is None:
            avisos.append("sin_mezcla")
        elif s["t_fin"] - s["t_mezcla"] < MEZCLA_FINAL_S:
            avisos.append("M_corta")
        fila = dict(run_id=run_id, puff=s["puff"], cantidad=d["meta"].get("cantidad", ""),
                    t_iny_s=round(s["t_iny"] - d["inicio"], 1), dur_P_s=round(p[1] - p[0], 1),
                    dur_M_s=NAN if m is None else round(s["t_fin"] - s["t_mezcla"], 1))
        for canal, col in (("pm25", 1), ("pm10", 2)):
            r = metricas_lcs(d["lcs"][:, 0], d["lcs"][:, col], s["t_iny"], base, p, m, e0[canal])
            fila.update({f"{canal}_{k}": v for k, v in r.items()})
        cv = {nombre: metricas_cv(d["cv"][:, 0], d["cv"][:, 1], d["cv"][:, 2], v)
              for nombre, v in (("base", base), ("P", p), ("M", m))}
        for nombre, c in cv.items():
            fila.update({f"cv_{k}_{nombre}": v for k, v in c.items()})
        fila["cv_detecta_P"] = veredicto(cv["P"], cv["base"])
        fila["cv_detecta_M"] = veredicto(cv["M"], cv["base"])
        fila["visible_inspeccion"] = ""
        fila["avisos"] = " ".join(avisos)
        filas.append(fila)
    return filas


def _unir_inspeccion(filas, ruta):
    with open(ruta, newline="", encoding="utf-8-sig") as fh:
        vis = {(int(r["run_id"]), int(r["puff"])): r["visible"].strip().lower() for r in csv.DictReader(fh)}
    for f in filas:
        f["visible_inspeccion"] = vis.get((f["run_id"], f["puff"]), "")


def _imprimir(filas):
    for f in filas:
        print(f">> Run {f['run_id']} · puff {f['puff']} ({f['cantidad'] or 'sin cantidad'})"
              + (f" · avisos: {f['avisos']}" if f["avisos"] else ""))
        print(f"   LCS PM10: base {f['pm10_base']:.1f} ± {f['pm10_sd_base']:.1f} (umbral {f['pm10_umbral']:.1f}) "
              f"| pico {f['pm10_pico']:+.1f} "
              f"a {f['pm10_t_pico']:.0f} s ({'' if f['pm10_medible_P'] else 'no '}medible) | "
              f"mezclado {f['pm10_mezcla']:+.1f} ({'' if f['pm10_medible_M'] else 'no '}medible)")
        print(f"   CV: frames con polvo base {f['cv_frac_base']:.2f} | P {f['cv_frac_P']:.2f} "
              f"(racha {f['cv_racha_P']}) -> {f['cv_detecta_P']} | M {f['cv_frac_M']:.2f} "
              f"(racha {f['cv_racha_M']}) -> {f['cv_detecta_M']}")

    p_det = sum(f["cv_detecta_P"] == "si" for f in filas)
    print(f"\n>> Fase P (puff): la CV detecta {p_det} de {len(filas)} puffs.")
    medibles = [f for f in filas if f["pm10_medible_M"]]
    vistos = [f for f in medibles if f["cv_detecta_M"] == "si"]
    if not medibles:
        print(">> Estado mezclado: ningún nivel medible por el LCS; la regla de E1 no se puede aplicar.")
    else:
        print(f">> Estado mezclado: la CV detecta {len(vistos)} de {len(medibles)} puffs con nivel "
              f"medible por el LCS.")
        if not vistos:
            print("   Regla del protocolo (§4, E1): la validación CV se hace solo con eventos de pluma (E6).")

    pares = [(f["visible_inspeccion"], f["cv_detecta_P"]) for f in filas
             if f["visible_inspeccion"] in ("si", "no") and f["cv_detecta_P"] in ("si", "no")]
    if pares:
        print(">> Inspección vs CV (fase P), n = {}:".format(len(pares)))
        for vi in ("si", "no"):
            print(f"   visible={vi}: CV si {sum(p == (vi, 'si') for p in pares)} · "
                  f"CV no {sum(p == (vi, 'no') for p in pares)}")


def _figuras(con, filas, salida):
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

    # 1. Serie de tiempo por run: PM10 del LCS arriba, detecciones de la CV abajo.
    for run_id in sorted({f["run_id"] for f in filas}):
        d = _cargar(con, run_id)
        t0 = d["inicio"]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True,
                                     gridspec_kw=dict(height_ratios=(3, 2)))
        a1.plot(d["lcs"][:, 0] - t0, d["lcs"][:, 2], color=NARANJA, lw=1.5)
        a1.set_ylabel("PM10 del LCS [µg/m³]")
        tcv, pos = d["cv"][:, 0] - t0, d["cv"][:, 1] > 0.5
        a2.scatter(tcv[~pos], np.zeros((~pos).sum()), s=3, color=TINTA2, alpha=0.3, lw=0)
        a2.scatter(tcv[pos], np.nan_to_num(d["cv"][pos, 2]), s=10, color=AZUL, lw=0)
        a2.set_ylabel("Área relativa (CV)")
        a2.set_xlabel("Tiempo desde el inicio del run [s]")
        for s in segmentar(d["eventos"], d["inicio"], d["fin"]):
            for ax in (a1, a2):
                ax.axvspan(s["t_iny"] - BASE_S - t0, s["t_iny"] - t0, color=GRILLA, lw=0)
                ax.axvline(s["t_iny"] - t0, color=TINTA, lw=1)
                if s["t_mezcla"] is not None:
                    ax.axvline(s["t_mezcla"] - t0, color=TINTA2, lw=1, ls="--")
        for ax in (a1, a2):
            ax.xaxis.set_major_formatter(coma)
            ax.yaxis.set_major_formatter(coma)
            ax.grid(color=GRILLA, lw=0.6)
            ax.set_axisbelow(True)
        a1.legend([Line2D([], [], color=TINTA, lw=1), Line2D([], [], color=TINTA2, lw=1, ls="--"),
                   Patch(color=GRILLA)], ["Inyección (puff)", "Ventiladores encendidos", "Línea base"],
                  loc="upper right", frameon=False, fontsize=8)
        cant = d["meta"].get("cantidad", "")
        fig.suptitle(f"E1 · run {run_id}" + (f" · {cant}" if cant else ""), fontsize=11, fontweight="bold")
        fig.tight_layout()
        rutas.append(os.path.join(salida, f"e1_run{run_id}.png"))
        fig.savefig(rutas[-1], dpi=150)
        plt.close(fig)

    # 2. Resumen: racha de frames con polvo vs aumento de PM10, en cada fase. Se grafica la
    #    racha y no la fracción: la fracción se diluye con el largo de la ventana (un puff
    #    visible 6 s en una fase P de 2 min da 0,05) y la racha es el criterio de detección.
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fase, xk, titulo in ((axs[0], "P", "pm10_pico", "Fase P: puff, ventiladores apagados"),
                                 (axs[1], "M", "pm10_mezcla", f"Fase M: mezclado, últimos {MEZCLA_FINAL_S:g} s")):
        ax.axhline(K_CONSEC, color=TINTA2, lw=1, ls=":")
        for f in filas:
            x, y = f[xk], f[f"cv_racha_{fase}"]
            if np.isnan(x) or f[f"cv_n_{fase}"] == 0:
                continue
            lleno = f[f"cv_detecta_{fase}"] == "si"
            ax.scatter(x, y, s=40, facecolors=AZUL if lleno else "none", edgecolors=AZUL, lw=1.5)
            if f["cantidad"]:
                ax.annotate(f["cantidad"], (x, y), xytext=(4, 4), textcoords="offset points",
                            fontsize=7.5, color=TINTA2)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("symlog", linthresh=K_CONSEC)
        ax.xaxis.set_major_formatter(coma)
        ax.yaxis.set_major_formatter(coma)
        ax.set_ylim(-0.3, 1.6 * max([2 * K_CONSEC] + [f[f"cv_racha_{k}"] for f in filas for k in "PM"]))
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Aumento de PM10 sobre la línea base [µg/m³]")
        ax.grid(color=GRILLA, lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Racha máxima de frames con polvo (CV)")
    fig.legend([Line2D([], [], marker="o", ls="", color=AZUL, markersize=7),
                Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=AZUL, markersize=7),
                Line2D([], [], color=TINTA2, lw=1, ls=":")],
               ["Detectado", "No detectado (o ambiguo)", f"Criterio: {K_CONSEC} frames seguidos"],
               loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    rutas.append(os.path.join(salida, "e1_visibilidad.png"))
    fig.savefig(rutas[-1], dpi=150)
    plt.close(fig)
    return rutas


def _autotest():
    """Dos runs E1 sintéticos (puff visible y puff débil) + un run E0 que no debe entrar."""
    import tempfile
    from almacenamiento import abrir_db, crear_run

    rng = np.random.default_rng(0)
    con = abrir_db(":memory:")
    T0 = 1.8e9

    def run_sintetico(meta, pico, mezcla, cv_pos):
        rid = crear_run(con, "real", meta)
        con.execute("UPDATE runs SET inicio = ?, fin = ? WHERE run_id = ?", (T0, T0 + 600, rid))
        for t in range(600):   # LCS a 1 Hz: base entera 5–6, pico con 20 s de retardo, meseta al mezclar
            pm = 5 + int(rng.integers(0, 2))
            if 320 <= t < 420:
                pm += pico * np.exp(-(t - 320) / 30)
            elif t >= 420:
                pm += mezcla
            con.execute("INSERT INTO lcs_raw (run_id, ts, pm25_raw, pm10_raw, checksum_ok) "
                        "VALUES (?, ?, ?, ?, 1)", (rid, T0 + t, pm / 2, pm))
        for k in range(1200):  # CV a 2 fps
            t = k / 2
            pos = any(a <= t < b for a, b in cv_pos)
            con.execute("INSERT INTO cv_raw (run_id, ts, hay_polvo, area_relativa) VALUES (?, ?, ?, ?)",
                        (rid, T0 + t, int(pos), 0.12 if pos else 0.0))
        con.executemany("INSERT INTO eventos VALUES (?, ?, ?, ?)",
                        [(rid, T0 + 300, "inyeccion", ""), (rid, T0 + 420, "nota", "Mezcla")])
        return rid

    def run_e0(sd_pm10, dur_s=1800):
        """E0: cámara limpia, PM10 entero alrededor de 5 con la σ pedida (1 Hz)."""
        rid = crear_run(con, "real", {"ensayo": "E0"})
        pm = np.maximum(0, np.round(5 + rng.normal(0, sd_pm10, dur_s)))
        con.executemany("INSERT INTO lcs_raw (run_id, ts, pm25_raw, pm10_raw, checksum_ok) "
                        "VALUES (?, ?, ?, ?, 1)", [(rid, T0 + t, v / 2, v) for t, v in enumerate(pm)])
        return rid

    a = run_sintetico({"ensayo": "E1", "cantidad": "pizca_x4"}, 80, 40, [(300, 306)])
    b = run_sintetico({"ensayo": "E1", "cantidad": "pizca_x1"}, 6, 2, [(250, 250.5), (301, 302)])
    e0_corto = run_sintetico({"ensayo": "E0"}, 0, 0, [])   # 10 min: nada queda tras el descarte
    e0_quieto, e0_ruidoso = run_e0(0.3), run_e0(3.0)
    assert runs_e1(con) == [a, b]

    # E0 quieto: σ < resolución, así que manda la base local (como antes del criterio 5C).
    quieto = sd_e0(con, e0_quieto)
    assert quieto["n"] == 1800 - int(DESCARTE_MIN * 60) and quieto["pm10"] < RESOLUCION_PM
    fa, = analizar_run(con, a, quieto)
    fb, = analizar_run(con, b, quieto)
    assert fa["cv_detecta_P"] == "si" and fa["cv_racha_P"] == 12 and fa["cv_detecta_M"] == "no"
    assert fa["pm10_medible_P"] and fa["pm10_medible_M"] and fa["pm10_t_pico"] == 20
    assert fb["cv_detecta_P"] == "no" and fb["cv_racha_base"] == 1
    assert fb["pm10_medible_P"] and not fb["pm10_medible_M"] and fb["pm10_umbral"] == K_SIGMA * RESOLUCION_PM
    assert fa["avisos"] == "" and fa["dur_M_s"] == 180

    # E0 ruidoso (σ ≈ 3): el límite de E0 supera a la base local y el puff débil deja de ser medible.
    ruidoso = sd_e0(con, e0_ruidoso)
    assert 2.5 < ruidoso["pm10"] < 3.5
    fb_r, = analizar_run(con, b, ruidoso)
    fa_r, = analizar_run(con, a, ruidoso)
    assert fb_r["pm10_umbral"] == K_SIGMA * ruidoso["pm10"] and not fb_r["pm10_medible_P"]
    assert fa_r["pm10_medible_P"] and fa_r["pm10_medible_M"]

    for malo in (e0_corto, a):   # E0 demasiado corto, o un run que no es E0
        try:
            sd_e0(con, malo)
            raise AssertionError(f"sd_e0 aceptó el run {malo}")
        except SystemExit:
            pass

    s, = segmentar([(10.0, "inyeccion", "")], 0.0, 100.0)   # sin marca de mezcla: todo es fase P
    assert s["t_mezcla"] is None and s["t_fin"] == 100.0
    assert racha_max([0, 1, 1, 0, 1, 1, 1]) == 3 and racha_max([]) == 0

    _imprimir([fa, fb])
    rutas = _figuras(con, [fa, fb], tempfile.mkdtemp(prefix="e1_autotest_"))
    print(">> Figuras de prueba:", *rutas, sep="\n   ")
    print(">> Autotest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="base de datos SQLite de la campaña")
    ap.add_argument("--runs", type=int, nargs="+", help="run_id a analizar (por defecto: los de ensayo=E1)")
    ap.add_argument("--run-e0", type=int,
                    help="run_id del E0 del mismo día: fija el límite de detección (criterio 5C)")
    ap.add_argument("--inspeccion", help="CSV run_id,puff,visible (si/no) de la inspección de los frames")
    ap.add_argument("--salida", default=os.path.join(os.path.dirname(AQUI), "resultados_E1"))
    ap.add_argument("--autotest", action="store_true", help="verifica el análisis con datos sintéticos")
    args = ap.parse_args()
    if args.autotest:
        _autotest()
        return
    if not args.db:
        ap.error("falta --db (o usa --autotest)")

    con = sqlite3.connect(args.db)
    if args.run_e0 is None:
        ap.error("falta --run-e0: el umbral de E1 usa el límite de detección del E0 del mismo día "
                 f"(criterio 5C). Runs E0 en la base: {runs_ensayo(con, 'E0') or 'ninguno'}")
    e0 = sd_e0(con, args.run_e0)
    print(f">> E0 (run {args.run_e0}, {e0['n']} lecturas tras {DESCARTE_MIN:g} min de descarte): "
          f"límite de detección PM2,5 {K_SIGMA * e0['pm25']:.1f} · PM10 {K_SIGMA * e0['pm10']:.1f} µg/m³")
    runs = args.runs or runs_e1(con)
    if not runs:
        raise SystemExit("no hay runs con ensayo=E1 en la base de datos (usa --runs)")
    filas = [f for r in runs for f in analizar_run(con, r, e0)]
    if not filas:
        raise SystemExit(f"runs {runs}: sin eventos de inyección (¿se lanzaron con --eventos?)")
    if args.inspeccion:
        _unir_inspeccion(filas, args.inspeccion)

    _imprimir(filas)
    os.makedirs(args.salida, exist_ok=True)
    ruta_csv = os.path.join(args.salida, "e1_puffs.csv")
    with open(ruta_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f">> Tabla por puff en {ruta_csv}")
    for ruta in _figuras(con, filas, args.salida):
        print(f">> Gráfico en {ruta}")


if __name__ == "__main__":
    main()
