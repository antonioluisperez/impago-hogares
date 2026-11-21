"""Entrena y compara modelos que predicen qué hogares al día caerán en impago al año siguiente.

Validación.
- Desarrollo con las transiciones que empiezan en 2019-2023, validación cruzada agrupada por hogar (un mismo hogar
  aparece en varias transiciones y no puede estar a la vez en entrenamiento y en prueba).
- Prueba final, la transición 2024 -> 2025, que el modelo nunca ha visto. Es lo que pasaría en producción.

Se miden dos trampas.
1. Validación aleatoria sin agrupar por hogar.
2. Meter en el problema a los hogares que ya están en impago. El retraso de este año predice el del año que viene
   y el modelo parece mucho mejor de lo que es para lo que importa, anticipar a quien hoy paga.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import AÑO_TEST, DATA_PROCESSED, N_FOLDS, RANDOM_STATE, REPORTS

NUM = [
    "renta_uc", "renta", "peso_transferencias", "recibe_ayuda_familia", "recibe_ayuda_exclusion", "recibe_ayuda_vivienda",
    "intereses_hipoteca", "coste_vivienda_mes", "alquiler_mes", "carga_vivienda", "tipo_vivienda", "habitaciones_por_persona",
    "fin_de_mes", "carga_prestamos", "tiene_prestamos", "no_puede_imprevistos", "no_puede_vacaciones", "no_puede_carne",
    "no_puede_calefaccion", "no_puede_coche", "no_puede_ordenador", "no_puede_muebles", "privaciones", "urbanizacion",
    "miembros", "menores_14", "menores_18", "mayores_65", "ocupados", "parados", "jubilados", "incapacitados", "temporales",
    "con_mala_salud", "intensidad_trabajo", "rentas_trabajo", "prestacion_paro", "peso_paro", "ref_edad", "ref_mujer",
    "ref_estudios_superiores", "ref_estudios_basicos", "ref_temporal", "ref_salud",
    "cambio_renta", "perdio_empleo", "mas_parados", "empeora_fin_de_mes", "retraso_año_anterior",
]
CAT = ["tenencia", "region", "ref_actividad"]
FEATURES = NUM + CAT
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=60, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, random_state=RANDOM_STATE, verbose=-1)


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CAT:
        X[c] = X[c].astype("string").fillna("desconocido").astype("category")
    return X


SIN_SEXO = [c for c in NUM if c != "ref_mujer"]
CAMPEON = "Regresión logística sin sexo"


def logistica(num: list) -> object:
    lineal = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])
    return make_pipeline(lineal, LogisticRegression(max_iter=2000, C=0.5))


def modelos() -> dict:
    arbol = ColumnTransformer([
        ("num", SimpleImputer(strategy="constant", fill_value=-1), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])
    return {
        "Regresión logística": logistica(NUM),
        "Random Forest": make_pipeline(arbol, RandomForestClassifier(n_estimators=400, min_samples_leaf=25, max_features=0.3,
                                                                     n_jobs=-1, random_state=RANDOM_STATE)),
        "LightGBM": lgb.LGBMClassifier(**LGB_PARAMS),
        # En crédito no se puede discriminar por sexo. El modelo final prescinde de esa variable
        CAMPEON: logistica(SIN_SEXO),
    }


def metricas(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    orden = np.argsort(-p)
    out = {"ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, np.clip(p, 0, 1))}
    for k in (0.10, 0.20):
        top = orden[: int(len(y) * k)]
        out[f"captura_top{int(k * 100)}"] = y[top].sum() / y.sum()
    out["lift_top10"] = y[orden[: int(len(y) * 0.10)]].mean() / y.mean()
    return out


def reglas(df: pd.DataFrame) -> dict:
    """Lo que haría alguien sin modelo. Puntuaciones simples que se pueden calcular con una pregunta o con la renta."""
    umbral = df.groupby("año")["renta_uc"].transform(lambda s: 0.6 * s.median())
    return {
        "Regla, llega a fin de mes con dificultad": (7 - df["fin_de_mes"].fillna(4)).to_numpy(),
        "Regla, renta por debajo del umbral de pobreza": ((df["renta_uc"] < umbral).astype(float) + 1e-6 * -df["renta_uc"].rank()).to_numpy(),
    }


def oof(modelo, X, y, grupos=None, n=N_FOLDS) -> np.ndarray:
    pred = np.zeros(len(y))
    if grupos is not None:
        split = GroupKFold(n_splits=n).split(X, y, grupos)
    else:
        split = StratifiedKFold(n_splits=n, shuffle=True, random_state=RANDOM_STATE).split(X, y)
    for tr, te in split:
        m = modelo.fit(X.iloc[tr], y.iloc[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1]
    return pred


def main() -> None:
    t = pd.read_csv(DATA_PROCESSED / "transiciones.csv")
    al_dia = t[t["algun_retraso"] == 0].reset_index(drop=True)
    dev, test = al_dia[al_dia["año"] < AÑO_TEST], al_dia[al_dia["año"] == AÑO_TEST]
    Xd, yd, Xt, yt = preparar(dev), dev["nuevo_impago"], preparar(test), test["nuevo_impago"]
    print(f"desarrollo {len(dev)} ({yd.sum()} impagos), prueba {len(test)} ({yt.sum()} impagos)")

    filas, pred_test, pred_oof = [], {}, {}
    for nombre, score in reglas(dev).items():
        filas.append({"modelo": nombre, "conjunto": "validación cruzada", **metricas(yd, score)})
    for nombre, score in reglas(test).items():
        filas.append({"modelo": nombre, "conjunto": "prueba 2024-2025", **metricas(yt, score)})
        pred_test[nombre] = score
    for nombre, m in modelos().items():
        pred_oof[nombre] = oof(m, Xd, yd, dev["hogar"])
        filas.append({"modelo": nombre, "conjunto": "validación cruzada", **metricas(yd, pred_oof[nombre])})
        pred_test[nombre] = m.fit(Xd, yd).predict_proba(Xt)[:, 1]
        filas.append({"modelo": nombre, "conjunto": "prueba 2024-2025", **metricas(yt, pred_test[nombre])})
        print(nombre, {k: round(v, 3) for k, v in filas[-1].items() if isinstance(v, float)})
    comp = pd.DataFrame(filas)
    comp.round(4).to_csv(REPORTS / "comparacion_modelos.csv", index=False)

    # Las dos trampas, medidas con LightGBM
    trampas = {"honesto": metricas(yd, pred_oof["LightGBM"])}
    trampas["validación aleatoria"] = metricas(yd, oof(lgb.LGBMClassifier(**LGB_PARAMS), Xd, yd, grupos=None))
    todos = t[t["año"] < AÑO_TEST].reset_index(drop=True)
    Xa = preparar(todos)
    Xa["retraso_este_año"] = todos["algun_retraso"]
    trampas["con hogares que ya están en impago"] = metricas(todos["algun_retraso_sig"], oof(lgb.LGBMClassifier(**LGB_PARAMS), Xa, todos["algun_retraso_sig"], todos["hogar"]))
    (REPORTS / "trampas_validacion.json").write_text(json.dumps(trampas, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: round(v["ROC_AUC"], 3) for k, v in trampas.items()})

    # Modelos finales y predicciones fuera de muestra para negocio y explicabilidad
    final = lgb.LGBMClassifier(**LGB_PARAMS).fit(Xd, yd)
    final.booster_.save_model(str(REPORTS / "modelo_lightgbm.txt"))
    import pickle
    with open(DATA_PROCESSED / "modelo_campeon.pkl", "wb") as f:
        pickle.dump(logistica(SIN_SEXO).fit(Xd, yd), f)
    cols = ["hogar", "año", "nuevo_impago", "renta_uc", "fin_de_mes", "tenencia", "region", "carga_vivienda", "coste_vivienda_mes"]
    out = test[cols].copy()
    for nombre, p in pred_test.items():
        out[nombre] = p
    out.to_csv(DATA_PROCESSED / "predicciones_test.csv", index=False)
    dev_out = dev[cols].copy()
    dev_out["LightGBM"] = pred_oof["LightGBM"]
    dev_out[CAMPEON] = pred_oof[CAMPEON]
    dev_out.to_csv(DATA_PROCESSED / "predicciones_oof.csv", index=False)
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
