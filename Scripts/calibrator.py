# -*- coding: utf-8 -*-
"""
calibrator.py
=============
Fuente ÚNICA de verdad de la calibración en línea del LCS: unidades, umbrales,
κ y la física κ-Köhler (§4.2.3 del informe).

Por qué existe este módulo: antes la calibración estaba repartida entre
`calibracion_rf_sintetica.py` (HR en fracción, umbral 0.90, corrección ÷GF²) y
`esqueleto_integracion.py` (HR en %, umbral 85, stub lineal etiquetado "rf").
Tres fuentes de verdad distintas -> resultados silenciosamente incorrectos al
conectar el modelo real. Ahora todo pasa por `Calibrator`.

Convenciones:
    - La interfaz pública recibe SIEMPRE la HR en % (0-100), igual que RawLCSReading.
    - La corrección κ-Köhler es de MASA: la masa escala con el volumen, así que
      C_seca = C_medida / GF³, con GF³ = 1 + κ·RH/(1−RH) (Ec. 4.1, Di Antonio et al.).
    - Sin modelo cargado, el calibrador NO inventa una corrección: devuelve el
      valor crudo con método "sin_calibrar" (dato honesto, recalibrable después).

Requisitos: numpy. `joblib` solo para cargar un modelo entrenado.
"""
import numpy as np

# κ del polvo mineral: la literatura lo ubica aprox. entre 0.01 y 0.08 (poco
# higroscópico). SUPUESTO a ajustar con datos de la campaña; no es un resultado.
KAPPA_POLVO_MINERAL = 0.05
RH_CLIP = 0.95            # evita la singularidad de RH/(1-RH) cuando RH -> 1

SIN_CALIBRAR = "sin_calibrar"
RF = "rf"
KOHLER = "kohler_fallback"


def kohler_gf3(rh_frac, kappa):
    """Factor de crecimiento volumétrico GF³ = 1 + κ·RH/(1−RH). RH en fracción [0,1)."""
    rh = np.clip(rh_frac, 0.0, RH_CLIP)
    return 1.0 + kappa * rh / (1.0 - rh)


def corregir_kohler(pm_medido, rh_frac, kappa):
    """Deshincha una concentración másica por humedad: C_seca = C_medida / GF³."""
    return pm_medido / kohler_gf3(rh_frac, kappa)


class Calibrator:
    """
    Calibración en línea de una lectura LCS.

    - Sin modelo  -> devuelve el crudo, método "sin_calibrar".
    - Con modelo  -> Random Forest para PM2.5 dentro del rango entrenado;
                     κ-Köhler si la HR supera `rh_max_pct` o si el PM2.5 crudo
                     supera `pm25_max` (un RF NO extrapola: fuera del rango de
                     entrenamiento satura en silencio).
    - PM10: el modelo actual solo calibra PM2.5; PM10 recibe solo la corrección
      física por humedad (su sesgo principal, el grueso subestimado, requiere un
      instrumento de referencia y queda declarado como limitación).
    """

    def __init__(self, modelo=None, features=None, rh_max_pct=85.0,
                 pm25_max=None, kappa=KAPPA_POLVO_MINERAL, rh_en_fraccion=True):
        self.modelo = modelo
        self.features = list(features) if features else None
        self.rh_max_pct = float(rh_max_pct)
        self.pm25_max = pm25_max
        self.kappa = float(kappa)
        self.rh_en_fraccion = rh_en_fraccion   # unidad de HR con que se entrenó el modelo

    @classmethod
    def sin_calibrar(cls):
        return cls()

    @classmethod
    def cargar(cls, ruta):
        """
        Crea el calibrador desde un .pkl guardado por calibracion_rf_sintetica.py
        (o por el entrenamiento con datos reales). `ruta=None` -> sin calibrar.
        """
        if ruta is None:
            return cls.sin_calibrar()
        import joblib
        d = joblib.load(ruta)
        unidad = d.get("rh_unidad", "fraccion")    # los .pkl antiguos usaban fracción
        rh_max = d.get("rh_max", 0.85)
        rh_max_pct = rh_max * 100.0 if unidad == "fraccion" else rh_max
        return cls(modelo=d["modelo"], features=d.get("features"),
                   rh_max_pct=rh_max_pct, pm25_max=d.get("pm25_max"),
                   kappa=d.get("kappa", KAPPA_POLVO_MINERAL),
                   rh_en_fraccion=(unidad == "fraccion"))

    def calibrar(self, pm1, pm25, pm10, temp_c, rh_pct):
        """Devuelve (pm25_cal, pm10_cal, metodo). HR de entrada en % (0-100)."""
        if self.modelo is None:
            return float(pm25), float(pm10), SIN_CALIBRAR

        rh_frac = rh_pct / 100.0
        pm10_cal = float(corregir_kohler(pm10, rh_frac, self.kappa))
        fuera_de_rango = (rh_pct > self.rh_max_pct or
                          (self.pm25_max is not None and pm25 > self.pm25_max))
        if fuera_de_rango:
            return float(corregir_kohler(pm25, rh_frac, self.kappa)), pm10_cal, KOHLER

        valores = {"pm1_raw": pm1, "pm25_raw": pm25, "pm10_raw": pm10,
                   "temp_c": temp_c, "rh": rh_frac if self.rh_en_fraccion else rh_pct}
        x = [[valores[f] for f in self.features]]
        pm25_cal = float(self.modelo.predict(x)[0])
        return pm25_cal, pm10_cal, RF


# --------------------------------------------------------------------------
# Auto-test: unidades, umbrales y rutas de decisión (sin modelo real).
# --------------------------------------------------------------------------
def _autotest():
    print(">> Auto-test del calibrador\n")

    # 1) Sin modelo -> crudo, etiquetado honestamente
    c = Calibrator.sin_calibrar()
    assert c.calibrar(10, 40, 60, 20, 50) == (40.0, 60.0, SIN_CALIBRAR)
    print("   [OK] sin modelo: devuelve el crudo con método 'sin_calibrar'")

    # 2) Köhler de masa: con κ=0.1 y RH=80% -> GF³ = 1.4
    assert abs(kohler_gf3(0.80, 0.1) - 1.4) < 1e-9
    assert abs(corregir_kohler(140.0, 0.80, 0.1) - 100.0) < 1e-9
    print("   [OK] κ-Köhler de masa: GF³(80%, κ=0.1)=1.4 -> 140 µg/m³ se corrige a 100")

    # 3) Rutas con un modelo falso que "predice" 999
    class _Falso:
        def predict(self, x): return [999.0]
    cf = Calibrator(modelo=_Falso(), features=["pm1_raw", "pm25_raw", "pm10_raw", "temp_c", "rh"],
                    rh_max_pct=85.0, pm25_max=500.0, kappa=0.1)
    assert cf.calibrar(10, 40, 60, 20, 50)[2] == RF
    assert cf.calibrar(10, 40, 60, 20, 90)[2] == KOHLER          # HR fuera de rango
    assert cf.calibrar(10, 900, 60, 20, 50)[2] == KOHLER         # PM fuera de rango
    print("   [OK] RF dentro de rango; κ-Köhler si HR>85% o PM2.5>500 (RF no extrapola)")

    # 4) Unidades: el modelo entrenado en fracción recibe 0.5, no 50
    class _Espia:
        def predict(self, x):
            self.x = x; return [1.0]
    esp = _Espia()
    Calibrator(modelo=esp, features=["rh"], rh_en_fraccion=True).calibrar(0, 0, 0, 0, 50)
    assert esp.x == [[0.5]], f"HR mal convertida: {esp.x}"
    print("   [OK] unidades: HR 50% llega al modelo como 0.5 (entrenado en fracción)\n")

    print(">> Todos los tests pasaron.")


if __name__ == "__main__":
    _autotest()
