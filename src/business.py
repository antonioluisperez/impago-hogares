"""Del modelo a decisiones. Todo se calcula sobre la prueba 2024 -> 2025, que el modelo no vio al entrenar.

1. Curva de captura. Si una entidad solo puede contactar a una parte de sus clientes al día, ¿a cuántos de los que
   van a dejar de pagar llega con el modelo, con las reglas de siempre o al azar?
2. Punto de equilibrio. Cuánto tiene que valer cada impago evitado para que la prevención salga rentable.
3. Escenario en euros para una cartera de 100.000 hogares, con sensibilidad a los supuestos.
4. Calibración y rendimiento por grupos (tenencia y comunidad autónoma).
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import COSTE_CONTACTO, DATA_PROCESSED, EFICACIA_PREVENCION, PERDIDA_POR_IMPAGO, REPORTS
from models import CAMPEON

CARTERA = 100_000
REGLAS = {"Regla, llega a fin de mes con dificultad": "fin de mes", "Regla, renta por debajo del umbral de pobreza": "umbral de pobreza"}
REGIONES = {"ES11": "Galicia", "ES12": "Asturias", "ES13": "Cantabria", "ES21": "País Vasco", "ES22": "Navarra",
            "ES23": "La Rioja", "ES24": "Aragón", "ES30": "Madrid", "ES41": "Castilla y León", "ES42": "Castilla-La Mancha",
            "ES43": "Extremadura", "ES51": "Cataluña", "ES52": "C. Valenciana", "ES53": "Baleares", "ES61": "Andalucía",
            "ES62": "Murcia", "ES63": "Ceuta", "ES64": "Melilla", "ES70": "Canarias"}


def captura(y: np.ndarray, score: np.ndarray, ks: np.ndarray) -> np.ndarray:
    orden = np.argsort(-score, kind="stable")
    acum = np.cumsum(y[orden]) / y.sum()
    return np.array([acum[max(int(len(y) * k) - 1, 0)] for k in ks])


def beneficio(cap: np.ndarray, ks: np.ndarray, tasa: float, coste=COSTE_CONTACTO, eficacia=EFICACIA_PREVENCION,
              perdida=PERDIDA_POR_IMPAGO, n=CARTERA) -> np.ndarray:
    impagos = tasa * n
    return cap * impagos * eficacia * perdida - ks * n * coste


def main() -> None:
    p = pd.read_csv(DATA_PROCESSED / "predicciones_test.csv")
    y = p["nuevo_impago"].to_numpy()
    tasa = y.mean()
    ks = np.round(np.arange(0.01, 1.0001, 0.01), 2)

    curvas = pd.DataFrame({"pct_contactado": ks, "modelo": captura(y, p[CAMPEON].to_numpy(), ks), "azar": ks})
    for col, corto in REGLAS.items():
        curvas[corto] = captura(y, p[col].to_numpy(), ks)
    curvas.round(4).to_csv(REPORTS / "curva_captura.csv", index=False)

    def fila(k):
        r = curvas.loc[np.isclose(curvas["pct_contactado"], k)].iloc[0]
        return {c: float(r[c]) for c in ["modelo", "fin de mes", "umbral de pobreza", "azar"]}

    # Punto de equilibrio. Contactar compensa si pérdida evitada por impago x eficacia > coste / precisión
    equilibrio = {}
    for k in (0.10, 0.20):
        f = fila(k)
        equilibrio[f"top{int(k * 100)}"] = {e: COSTE_CONTACTO / (cap * tasa / k) for e, cap in f.items()}

    # Escenario en euros para una cartera de 100.000 hogares al día
    ben = pd.DataFrame({"pct_contactado": ks, "modelo": beneficio(curvas["modelo"].to_numpy(), ks, tasa),
                        "fin de mes": beneficio(curvas["fin de mes"].to_numpy(), ks, tasa),
                        "azar": beneficio(ks, ks, tasa)})
    ben.round({"modelo": 0, "fin de mes": 0, "azar": 0}).to_csv(REPORTS / "beneficio.csv", index=False)
    k_opt = float(ben.loc[ben["modelo"].idxmax(), "pct_contactado"])
    sens = []
    for nombre, kw in [("base", {}), ("contacto a 10 €", {"coste": 10}), ("contacto a 50 €", {"coste": 50}),
                       ("eficacia del 15 %", {"eficacia": 0.15}), ("eficacia del 50 %", {"eficacia": 0.5}),
                       ("pérdida de 500 €", {"perdida": 500}), ("pérdida de 2.000 €", {"perdida": 2000})]:
        b = beneficio(curvas["modelo"].to_numpy(), ks, tasa, **kw)
        bf = beneficio(curvas["fin de mes"].to_numpy(), ks, tasa, **kw)
        sens.append({"escenario": nombre, "pct_optimo": float(ks[b.argmax()]), "beneficio_modelo": float(b.max()),
                     "beneficio_regla_fin_de_mes": float(max(bf.max(), 0))})
    pd.DataFrame(sens).round(2).to_csv(REPORTS / "sensibilidad.csv", index=False)

    # Calibración por deciles de riesgo
    p["decil"] = pd.qcut(p[CAMPEON].rank(method="first"), 10, labels=range(1, 11))
    cal = p.groupby("decil", observed=True).agg(hogares=("hogar", "size"), riesgo_predicho=(CAMPEON, "mean"),
                                                 impago_real=("nuevo_impago", "mean"))
    cal.round(4).to_csv(REPORTS / "calibracion.csv")

    # Rendimiento por grupos
    p["comunidad"] = p["region"].map(REGIONES)
    grupos = []
    for col in ("tenencia", "comunidad"):
        for g, s in p.groupby(col):
            if s["nuevo_impago"].sum() < 15:
                continue
            grupos.append({"tipo": col, "grupo": g, "hogares": len(s), "impagos": int(s["nuevo_impago"].sum()),
                           "tasa_real": s["nuevo_impago"].mean(), "riesgo_predicho": s[CAMPEON].mean(),
                           "ROC_AUC": roc_auc_score(s["nuevo_impago"], s[CAMPEON])})
    pd.DataFrame(grupos).round(4).to_csv(REPORTS / "rendimiento_por_grupo.csv", index=False)

    base = ben.loc[np.isclose(ben["pct_contactado"], 0.10)].iloc[0]
    resumen = {
        "hogares_prueba": int(len(y)), "impagos_prueba": int(y.sum()), "tasa_nuevo_impago": float(tasa),
        "captura_top10": fila(0.10), "captura_top20": fila(0.20),
        "precision_top10_modelo": float(fila(0.10)["modelo"] * tasa / 0.10),
        "equilibrio_perdida_x_eficacia_eur": equilibrio,
        "supuestos": {"cartera": CARTERA, "coste_contacto": COSTE_CONTACTO, "eficacia": EFICACIA_PREVENCION,
                      "perdida_por_impago": PERDIDA_POR_IMPAGO},
        "beneficio_top10": {"modelo": float(base["modelo"]), "fin de mes": float(base["fin de mes"]), "azar": float(base["azar"])},
        "pct_contacto_optimo": k_opt, "beneficio_optimo": float(ben["modelo"].max()),
        "beneficio_optimo_regla_fin_de_mes": float(ben["fin de mes"].max()),
    }
    (REPORTS / "negocio_resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(pd.DataFrame(sens).round(0).to_string(index=False))
    print(cal.round(3).to_string())
    print(pd.DataFrame(grupos).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
