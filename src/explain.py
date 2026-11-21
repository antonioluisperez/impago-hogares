"""Explicabilidad del modelo final y comprobación con LightGBM.

- Regresión logística. En un modelo lineal los valores SHAP exactos son coeficiente x (valor - media), en la escala
  del logaritmo de las probabilidades. Se suman por variable original (las categorías y los indicadores de vacío
  se agregan a su variable).
- LightGBM. TreeSHAP nativo (pred_contrib=True), que da los mismos valores que la librería shap.
- Si las dos explicaciones coinciden en lo importante, la conclusión no depende del modelo.
- Efecto de cada variable como riesgo medio predicho frente a impago real por tramos, sobre la prueba 2024-2025.
"""
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import AÑO_TEST, DATA_PROCESSED, REPORTS
from models import CAMPEON, FEATURES, preparar

NOMBRES = {
    "fin_de_mes": "Cómo llega a fin de mes", "no_puede_imprevistos": "No puede afrontar imprevistos",
    "retraso_año_anterior": "Retraso en algún pago el año anterior", "tenencia": "Régimen de la vivienda",
    "renta_uc": "Renta por unidad de consumo", "renta": "Renta del hogar", "carga_vivienda": "Peso del coste de la vivienda",
    "privaciones": "Privaciones materiales", "carga_prestamos": "Carga de los préstamos", "tiene_prestamos": "Tiene préstamos",
    "region": "Comunidad autónoma", "parados": "Personas en paro", "ocupados": "Personas que trabajan",
    "intensidad_trabajo": "Intensidad de trabajo", "ref_edad": "Edad de la persona de referencia",
    "ref_actividad": "Actividad de la persona de referencia", "menores_18": "Menores de 18", "menores_14": "Menores de 14",
    "miembros": "Miembros del hogar", "no_puede_vacaciones": "No puede irse de vacaciones", "no_puede_coche": "No puede tener coche",
    "no_puede_calefaccion": "No puede mantener la casa caliente", "no_puede_carne": "No puede comer carne o pescado",
    "no_puede_muebles": "No puede cambiar muebles", "no_puede_ordenador": "No puede tener ordenador",
    "peso_transferencias": "Peso de las ayudas en la renta", "recibe_ayuda_exclusion": "Cobra ayuda contra la exclusión",
    "recibe_ayuda_vivienda": "Cobra ayuda a la vivienda", "recibe_ayuda_familia": "Cobra ayuda familiar",
    "coste_vivienda_mes": "Coste de la vivienda al mes", "alquiler_mes": "Alquiler al mes", "intereses_hipoteca": "Intereses de hipoteca",
    "cambio_renta": "Cambio de renta frente al año anterior", "perdio_empleo": "Perdió un empleo", "mas_parados": "Más parados que el año anterior",
    "empeora_fin_de_mes": "Le cuesta más llegar a fin de mes", "ref_estudios_superiores": "Persona de referencia con estudios superiores",
    "ref_estudios_basicos": "Persona de referencia con estudios básicos", "ref_temporal": "Persona de referencia con contrato temporal",
    "ref_salud": "Salud de la persona de referencia", "con_mala_salud": "Miembros con mala salud", "mayores_65": "Mayores de 65",
    "jubilados": "Jubilados", "incapacitados": "Incapacitados para trabajar", "temporales": "Contratos temporales",
    "rentas_trabajo": "Rentas del trabajo", "prestacion_paro": "Prestación por desempleo", "peso_paro": "Peso del paro en la renta",
    "urbanizacion": "Grado de urbanización", "tipo_vivienda": "Tipo de vivienda", "habitaciones_por_persona": "Habitaciones por persona",
    "ref_mujer": "Persona de referencia mujer",
}


def contribuciones_lineales(modelo, X: pd.DataFrame, X_ref: pd.DataFrame) -> pd.DataFrame:
    ct, lr = modelo[0], modelo[-1]
    Z, Zref = ct.transform(X), ct.transform(X_ref)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    Zref = Zref.toarray() if hasattr(Zref, "toarray") else Zref
    c = lr.coef_[0] * (Z - Zref.mean(axis=0))
    cols = ct.get_feature_names_out()
    originales = sorted(FEATURES, key=len, reverse=True)
    destino = []
    for n in cols:
        n = n.split("__", 1)[1].replace("missingindicator_", "")
        destino.append(next(f for f in originales if n == f or n.startswith(f + "_")))
    return pd.DataFrame(c, columns=destino, index=X.index).T.groupby(level=0).sum().T


def main() -> None:
    t = pd.read_csv(DATA_PROCESSED / "transiciones.csv")
    al_dia = t[t["algun_retraso"] == 0].reset_index(drop=True)
    dev, test = al_dia[al_dia["año"] < AÑO_TEST], al_dia[al_dia["año"] == AÑO_TEST].reset_index(drop=True)
    with open(DATA_PROCESSED / "modelo_campeon.pkl", "rb") as f:
        modelo = pickle.load(f)
    Xd, Xt = preparar(dev), preparar(test)

    lin = contribuciones_lineales(modelo, Xt, Xd)
    imp_lin = lin.abs().mean().sort_values(ascending=False)
    booster = lgb.Booster(model_file=str(REPORTS / "modelo_lightgbm.txt"))
    shap = booster.predict(Xt, pred_contrib=True)[:, :-1]
    imp_lgb = pd.Series(np.abs(shap).mean(axis=0), index=Xt.columns).sort_values(ascending=False)
    imp = pd.DataFrame({"logistica": imp_lin, "lightgbm": imp_lgb}).fillna(0)
    imp["nombre"] = imp.index.map(lambda c: NOMBRES.get(c, c))
    imp = imp.sort_values("logistica", ascending=False)
    imp.round(4).to_csv(REPORTS / "importancia.csv")
    top_lin, top_lgb = list(imp_lin.index[:10]), list(imp_lgb.index[:10])
    print("coinciden en el top 10:", len(set(top_lin) & set(top_lgb)), sorted(set(top_lin) & set(top_lgb)))

    # Efecto por tramos en la prueba, riesgo medio predicho frente a impago real
    test["riesgo"] = modelo.predict_proba(Xt)[:, 1]
    tramos = {
        "fin_de_mes": test["fin_de_mes"],
        "carga_vivienda": pd.cut(test["carga_vivienda"], [-0.01, 0.1, 0.2, 0.3, 0.4, 3], labels=["<10 %", "10-20 %", "20-30 %", "30-40 %", ">40 %"]),
        "renta_uc": pd.qcut(test["renta_uc"].rank(method="first"), 5, labels=["20 % más pobre", "2.º quintil", "3.º quintil", "4.º quintil", "20 % más rico"]),
        "parados": test["parados"].clip(upper=2).map({0: "nadie", 1: "una persona", 2: "dos o más"}),
        "tenencia": test["tenencia"],
        "retraso_año_anterior": test["retraso_año_anterior"].map({0: "no", 1: "sí"}).fillna("sin dato"),
    }
    efectos = []
    for var, g in tramos.items():
        r = test.groupby(g, observed=True).agg(hogares=("hogar", "size"), riesgo_predicho=("riesgo", "mean"), impago_real=("nuevo_impago", "mean"))
        for k, v in r.iterrows():
            efectos.append({"variable": var, "tramo": str(k), **v.to_dict()})
    pd.DataFrame(efectos).round(4).to_csv(REPORTS / "efectos.csv", index=False)

    # Odds ratio de las variables más claras, por cada paso de la variable original
    coef = pd.Series(modelo[-1].coef_[0], index=modelo[0].get_feature_names_out())
    escala = modelo[0].named_transformers_["num"][-1].scale_
    nums = [n for n in modelo[0].named_transformers_["num"].get_feature_names_out() if not n.startswith("missingindicator")]
    odds = {}
    for v in ["fin_de_mes", "no_puede_imprevistos", "retraso_año_anterior", "parados", "privaciones", "tiene_prestamos"]:
        i = nums.index(v)
        odds[v] = float(np.exp(coef[f"num__{v}"] / escala[i]))
    # Caso concreto, el hogar de mayor riesgo con renta por encima de la mediana (para que no sea el caso obvio)
    cand = test[test["renta_uc"] > test["renta_uc"].median()].sort_values("riesgo", ascending=False)
    i = cand.index[0]
    caso = {"riesgo": float(test.loc[i, "riesgo"]), "cayo_en_impago": int(test.loc[i, "nuevo_impago"]),
            "tenencia": test.loc[i, "tenencia"], "fin_de_mes": float(test.loc[i, "fin_de_mes"]),
            "miembros": int(test.loc[i, "miembros"]), "parados": float(test.loc[i, "parados"]),
            "contribuciones": {NOMBRES.get(k, k): round(float(v), 3) for k, v in lin.loc[i].sort_values(key=abs, ascending=False).head(6).items()}}
    out = {"odds_ratio_por_paso": odds, "top10_logistica": [NOMBRES.get(c, c) for c in top_lin],
           "top10_lightgbm": [NOMBRES.get(c, c) for c in top_lgb], "caso": caso}
    (REPORTS / "explicabilidad.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(pd.DataFrame(efectos).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
