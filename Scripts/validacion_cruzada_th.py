# -*- coding: utf-8 -*-
"""
validacion_cruzada_th.py
========================
Validación cruzada de temperatura y humedad: PMS5003T (interno) vs SHT (externo, junto a la
entrada del PMS). Es el análisis del ensayo E0 del protocolo v2.

Método de Bland–Altman (estándar para comparar dos instrumentos que miden lo mismo):
    - sesgo = media de (PMS5003T − SHT)
    - límites de concordancia al 95 % = sesgo ± 1,96 · desviación estándar de la diferencia
Además: error absoluto medio, deriva de la diferencia en el tiempo y, solo si el rango lo
permite, correlación de Pearson y pendiente de la regresión.

Criterios fijados antes de medir E0 (03-nov, a partir de la corrida de prueba del SHT45):
    1. Se descartan los primeros DESCARTE_MIN minutos desde la primera lectura (estabilización):
       en la prueba, la diferencia de T derivó ~0,3 °C en 2 min con el sistema recién encendido.
    2. Se compara también el PUNTO DE ROCÍO (fórmula de Magnus). Si ambos sensores midieran el
       mismo aire y solo difiriera su temperatura, sus puntos de rocío coincidirían: un sesgo en
       el punto de rocío indica un error propio de la T o la HR del PMS, no "otro aire".
    3. r y pendiente se informan solo si el rango del SHT es >= RANGO_MIN (10 veces la resolución
       de 0,1 del PMS5003T). Con menos rango domina la cuantización y no se interpretan.
    4. La figura incluye la serie de tiempo: Bland–Altman supone una diferencia estable y no
       muestra derivas.

Lectura esperada: si el PMS5003T se autocalienta, su T saldrá MAYOR y su HR MENOR que las del
SHT, con puntos de rocío iguales.

Requisitos: numpy, matplotlib.
Uso:
    python validacion_cruzada_th.py --db datos_campania.sqlite --run 3
    python validacion_cruzada_th.py --db datos_campania.sqlite --run 3 --descartar-min 0   # prueba corta
    python validacion_cruzada_th.py --autotest
"""
import os
import sqlite3
import argparse

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))

DESCARTE_MIN = 10.0              # minutos iniciales descartados (estabilización)
RESOLUCION_PMS = 0.1             # el PMS5003T entrega T y HR con un decimal
RANGO_MIN = 10 * RESOLUCION_PMS  # rango mínimo del SHT para interpretar r y pendiente
A_MAGNUS, B_MAGNUS = 17.62, 243.12   # Magnus sobre agua (constantes de la Guía CIMO de la OMM)

# Paleta del proyecto: azul = PMS5003T (instrumento evaluado), naranja = SHT (referencia).
AZUL, NARANJA = "#2a78d6", "#eb6834"
TINTA, TINTA2, GRILLA, FONDO = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
NAN = float("nan")

VARIABLES = (("T", "Temperatura", "°C"), ("HR", "Humedad relativa", "%"), ("Td", "Punto de rocío", "°C"))


def punto_rocio(t_c, rh_pct):
    """Punto de rocío [°C] por la fórmula de Magnus."""
    g = np.log(np.clip(rh_pct, 0.1, 100) / 100) + A_MAGNUS * t_c / (B_MAGNUS + t_c)
    return B_MAGNUS * g / (A_MAGNUS - g)


def bland_altman(pms, ref, t_min):
    d = pms - ref
    sesgo, sd = d.mean(), d.std(ddof=1)
    r = dict(n=len(d), sesgo=sesgo, lim_inf=sesgo - 1.96 * sd, lim_sup=sesgo + 1.96 * sd,
             mae=np.abs(d).mean(), deriva=np.polyfit(t_min, d, 1)[0], rango_ref=np.ptp(ref),
             r=NAN, pendiente=NAN)
    if r["rango_ref"] >= RANGO_MIN:
        r["r"] = np.corrcoef(pms, ref)[0, 1]
        r["pendiente"] = np.polyfit(ref, pms, 1)[0]
    return r


def analizar(con, run, descartar_min=DESCARTE_MIN):
    """Lee el run, descarta la estabilización y calcula Bland–Altman para T, HR y punto de rocío."""
    filas = con.execute("SELECT ts, temp_c, rh_pct, temp_ext_c, rh_ext_pct FROM lcs_raw "
                        "WHERE run_id = ? AND checksum_ok = 1 AND temp_c IS NOT NULL AND rh_pct IS NOT NULL "
                        "AND temp_ext_c IS NOT NULL AND rh_ext_pct IS NOT NULL ORDER BY ts",
                        (run,)).fetchall()
    total = con.execute("SELECT COUNT(*) FROM lcs_raw WHERE run_id = ?", (run,)).fetchone()[0]
    if len(filas) < 3:
        raise SystemExit(f"run {run}: {len(filas)} lecturas con SHT (de {total}); se necesitan >= 3")
    ts, t_pms, h_pms, t_sht, h_sht = (np.array(c, float) for c in zip(*filas))
    t_min = (ts - ts[0]) / 60
    serie = {"T": (t_pms, t_sht), "HR": (h_pms, h_sht),
             "Td": (punto_rocio(t_pms, h_pms), punto_rocio(t_sht, h_sht))}
    usar = t_min >= descartar_min
    if usar.sum() < 3:
        raise SystemExit(f"run {run}: dura {t_min[-1]:.1f} min y se descartan los primeros "
                         f"{descartar_min:g}; quedan {usar.sum()} lecturas. "
                         f"Para una corrida de prueba corta, usar --descartar-min 0")
    res = {k: bland_altman(pms[usar], ref[usar], t_min[usar]) for k, (pms, ref) in serie.items()}
    return dict(run=run, total=total, n_sht=len(filas), t_min=t_min, usar=usar,
                descartar_min=descartar_min, serie=serie, res=res)


def _imprimir(a):
    print(f">> Run {a['run']}: {a['n_sht']} lecturas con ambas fuentes (de {a['total']}); "
          f"descartados los primeros {a['descartar_min']:g} min -> se analizan {a['usar'].sum()}")
    for k, nombre, u in VARIABLES:
        r = a["res"][k]
        linea = (f"   {nombre + ' [' + u + ']':24s}: sesgo PMS−SHT = {r['sesgo']:+.2f} | límites 95 % "
                 f"[{r['lim_inf']:+.2f}, {r['lim_sup']:+.2f}] | MAE = {r['mae']:.2f} | "
                 f"deriva = {r['deriva']:+.3f} {u}/min | ")
        if np.isnan(r["r"]):
            linea += f"r y pendiente no interpretables (rango del SHT {r['rango_ref']:.2f} < {RANGO_MIN:g})"
        else:
            linea += f"r = {r['r']:.3f} | pendiente = {r['pendiente']:.2f}"
        print(linea)


def figura(a, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "text.color": TINTA, "axes.labelcolor": TINTA, "axes.edgecolor": TINTA2,
        "xtick.color": TINTA2, "ytick.color": TINTA2,
        "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    })
    coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

    def c(x, d=2):
        return f"{x:+.{d}f}".replace(".", ",")

    t, usar = a["t_min"], a["usar"]
    fig, axs = plt.subplots(3, 3, figsize=(15, 11))
    for fila, (k, nombre, u) in enumerate(VARIABLES):
        pms, ref = a["serie"][k]
        r = a["res"][k]

        ax = axs[fila, 0]   # serie de tiempo
        if a["descartar_min"] > 0:
            ax.axvspan(0, min(a["descartar_min"], t[-1]), color=GRILLA, lw=0, label="Descartado (estabilización)")
        ax.plot(t, ref, color=NARANJA, lw=1.5, label="SHT (referencia)")
        ax.plot(t, pms, color=AZUL, lw=1.5, label="PMS5003T")
        ax.set_xlabel("Tiempo desde la primera lectura [min]")
        ax.set_ylabel(f"{nombre} [{u}]")
        ax.set_title(f"{nombre}: serie de tiempo", fontsize=10)
        if fila == 0:
            ax.legend(fontsize=8, frameon=False)

        ax = axs[fila, 1]   # dispersión
        p, q = pms[usar], ref[usar]
        ax.scatter(q, p, s=10, alpha=0.5, color=AZUL, lw=0)
        lim = [min(q.min(), p.min()), max(q.max(), p.max())]
        ax.plot(lim, lim, color=TINTA2, ls="--", lw=1, label="y = x")
        ax.set_xlabel(f"SHT — {nombre} [{u}]")
        ax.set_ylabel(f"PMS5003T — {nombre} [{u}]")
        ax.set_title(f"r no interpretable (rango del SHT {c(r['rango_ref'])[1:]} {u})" if np.isnan(r["r"])
                     else f"r = {c(r['r'], 3)} · pendiente = {c(r['pendiente'])}", fontsize=10)
        ax.legend(fontsize=8, frameon=False)

        ax = axs[fila, 2]   # Bland–Altman
        ax.scatter((p + q) / 2, p - q, s=10, alpha=0.5, color=AZUL, lw=0)
        ax.axhline(r["sesgo"], color=TINTA, lw=1.2)
        for y in (r["lim_inf"], r["lim_sup"]):
            ax.axhline(y, color=TINTA2, ls="--", lw=1)
        ax.set_xlabel(f"Media de ambos — {nombre} [{u}]")
        ax.set_ylabel(f"PMS5003T − SHT [{u}]")
        ax.set_title(f"Bland–Altman: sesgo {c(r['sesgo'])} · límites [{c(r['lim_inf'])}; {c(r['lim_sup'])}]",
                     fontsize=10)

        for ax in axs[fila]:
            ax.xaxis.set_major_formatter(coma)
            ax.yaxis.set_major_formatter(coma)
            ax.grid(color=GRILLA, lw=0.6)
            ax.set_axisbelow(True)
    fig.suptitle(f"Validación cruzada T/HR: PMS5003T vs SHT (run {a['run']}, n = {usar.sum()})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def _autotest():
    """Punto de rocío, criterio de rango, deriva y descarte, con datos sintéticos."""
    import tempfile
    from almacenamiento import abrir_db, crear_run

    assert abs(punto_rocio(25.0, 50.0) - 13.85) < 0.05
    # Mismo aire visto a otra temperatura -> mismo punto de rocío.
    td, t2 = 14.0, 23.0
    rh2 = 100 * np.exp(A_MAGNUS * td / (B_MAGNUS + td) - A_MAGNUS * t2 / (B_MAGNUS + t2))
    assert abs(punto_rocio(t2, rh2) - td) < 1e-9

    t_min = np.linspace(0, 20, 200)
    ref = 25 + 0.01 * np.sin(t_min)                     # rango ~0,02: r no interpretable
    r = bland_altman(ref - 2 + 0.05 * t_min, ref, t_min)
    assert np.isnan(r["r"]) and abs(r["deriva"] - 0.05) < 1e-9
    ref = 20 + 0.5 * t_min                              # rango 10 °C: r interpretable
    r = bland_altman(ref - 2, ref, t_min)
    assert abs(r["r"] - 1) < 1e-9 and abs(r["pendiente"] - 1) < 1e-9 and abs(r["sesgo"] + 2) < 1e-9

    con = abrir_db(":memory:")
    run = crear_run(con, "real", {"ensayo": "E0"})
    for s in range(30 * 60):                            # 30 min a 1 Hz
        con.execute("INSERT INTO lcs_raw (run_id, ts, temp_c, rh_pct, temp_ext_c, rh_ext_pct, checksum_ok) "
                    "VALUES (?, ?, 23.0, 45.0, 25.4, 49.0, 1)", (run, 1.8e9 + s))
    a = analizar(con, run)
    assert a["usar"].sum() == 20 * 60 and abs(a["res"]["T"]["sesgo"] + 2.4) < 1e-9
    assert a["res"]["Td"]["sesgo"] < -3                 # mismo patrón de la prueba del 03-nov
    try:
        analizar(con, run, descartar_min=31)
        raise AssertionError("debió rechazar un descarte mayor que la corrida")
    except SystemExit:
        pass

    _imprimir(a)
    ruta = os.path.join(tempfile.mkdtemp(prefix="e0_autotest_"), "validacion_th.png")
    figura(a, ruta)
    print(f">> Figura de prueba: {ruta}")
    print(">> Autotest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="base de datos SQLite de la campaña")
    ap.add_argument("--run", type=int, help="run_id a analizar")
    ap.add_argument("--descartar-min", type=float, default=DESCARTE_MIN,
                    help=f"minutos iniciales descartados (por defecto {DESCARTE_MIN:g}; 0 en pruebas cortas)")
    ap.add_argument("--salida", default=os.path.join(os.path.dirname(AQUI), "resultados_E0"))
    ap.add_argument("--autotest", action="store_true", help="verifica el análisis con datos sintéticos")
    args = ap.parse_args()
    if args.autotest:
        _autotest()
        return
    if not args.db or args.run is None:
        ap.error("faltan --db y --run (o usa --autotest)")

    a = analizar(sqlite3.connect(args.db), args.run, args.descartar_min)
    _imprimir(a)
    os.makedirs(args.salida, exist_ok=True)
    ruta = os.path.join(args.salida, f"validacion_th_run{args.run}.png")
    figura(a, ruta)
    print(f">> Gráfico en {ruta}")


if __name__ == "__main__":
    main()
