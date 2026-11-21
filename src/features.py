"""Une los ficheros longitudinales de la ECV y construye el dataset de transiciones de un año al siguiente.

Unidad de análisis, un hogar observado en el año t y en el t+1.
Variables, todo lo que se sabe del hogar en t (renta, trabajo, vivienda, privaciones, quién es la persona de referencia).
Objetivo, si en t+1 se retrasa en algún pago (hipoteca o alquiler, facturas, préstamos o compras a plazos).
Nunca se usa nada medido en t+1 como variable.
"""
import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW, PERIODOS

TEXTO = {"DB020", "DB040", "HB020", "PB020", "RB020"}


def leer(tipo: str) -> pd.DataFrame:
    """Lee el fichero D, H, R o P de todos los periodos y se queda con la versión más reciente de cada registro."""
    frames = []
    for orden, periodo in enumerate(PERIODOS):
        f = next((DATA_RAW / periodo).glob(f"ECV_L{tipo.lower()}_*.tab"))
        df = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
        df.columns = [c.strip('"') for c in df.columns]
        cols = {}
        for c in df.columns:
            v = df[c].str.strip().str.strip('"').str.strip()
            cols[c] = v if c in TEXTO else pd.to_numeric(v, errors="coerce")
        df = pd.DataFrame(cols)
        df["_orden"] = orden
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    año, ident = {"D": ("DB010", "DB030"), "H": ("HB010", "HB030"), "R": ("RB010", "RB030"), "P": ("PB010", "PB030")}[tipo]
    # El mismo hogar aparece en varios ficheros. El INE revisa ligeramente las rentas, se usa la última publicación
    df = df.sort_values("_orden").drop_duplicates([año, ident], keep="last").drop(columns="_orden")
    return df


def si_no(s: pd.Series) -> pd.Series:
    """1 = sí, 2 o 3 = no. Devuelve 1/0 y NaN si no aplica."""
    return s.map({1: 1.0, 2: 0.0, 3: 0.0})


def retraso(s: pd.Series) -> pd.Series:
    """Variables HS011, HS021 y HS031. 1 = sí una vez, 2 = sí dos o más veces, 3 = no. NaN si no aplica."""
    return s.map({1: 1.0, 2: 1.0, 3: 0.0})


def personas(r: pd.DataFrame, p: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """Composición del hogar y situación de sus miembros, agregadas por hogar y año."""
    r = r.rename(columns={"RB010": "año", "RB030": "persona", "RB040": "hogar"})
    r = r[r["RB110"].isin([1, 2, 3, 4])]  # miembros actuales del hogar
    r["edad"] = r["año"] - r["RB080"]
    g = r.groupby(["hogar", "año"]).agg(
        miembros=("persona", "size"),
        menores_14=("edad", lambda e: (e < 14).sum()),
        menores_18=("edad", lambda e: (e < 18).sum()),
        mayores_65=("edad", lambda e: (e >= 65).sum()))
    g["adultos"] = g["miembros"] - g["menores_14"]
    g["unidades_consumo"] = 1 + 0.5 * (g["adultos"] - 1).clip(lower=0) + 0.3 * g["menores_14"]

    p = p.rename(columns={"PB010": "año", "PB030": "persona"}).copy()
    p["hogar"] = p["persona"] // 100
    p["edad"] = p["año"] - p["PB140"]
    p["trabaja"] = (p["PL032"] == 1).astype(float)
    p["parado"] = (p["PL032"] == 2).astype(float)
    p["jubilado"] = (p["PL032"] == 3).astype(float)
    p["incapacitado"] = (p["PL032"] == 4).astype(float)
    p["temporal"] = p["PL141"].isin([11, 12]).astype(float)
    p["mala_salud"] = p["PH010"].isin([4, 5]).astype(float)
    p["en_edad_trabajar"] = p["edad"].between(18, 64).astype(float)
    p["rentas_trabajo"] = p[["PY010N", "PY050N"]].fillna(0).sum(axis=1)
    p["prestacion_paro"] = p["PY090N"].fillna(0)
    q = p.groupby(["hogar", "año"]).agg(
        ocupados=("trabaja", "sum"), parados=("parado", "sum"), jubilados=("jubilado", "sum"),
        incapacitados=("incapacitado", "sum"), temporales=("temporal", "sum"), con_mala_salud=("mala_salud", "sum"),
        en_edad_trabajar=("en_edad_trabajar", "sum"), rentas_trabajo=("rentas_trabajo", "sum"),
        prestacion_paro=("prestacion_paro", "sum"))
    q["intensidad_trabajo"] = q["ocupados"] / q["en_edad_trabajar"].replace(0, np.nan)

    # Persona de referencia, la primera responsable de la vivienda (HB080)
    ref = h[["HB030", "HB010", "HB080"]].rename(columns={"HB030": "hogar", "HB010": "año", "HB080": "persona"})
    ref = ref.merge(p[["persona", "año", "edad", "PB150", "PE041", "PL032", "PL141", "PH010", "PB190"]], on=["persona", "año"], how="left")
    ref = ref.rename(columns={"edad": "ref_edad", "PB150": "ref_sexo", "PE041": "ref_estudios", "PL032": "ref_actividad",
                              "PL141": "ref_contrato", "PH010": "ref_salud", "PB190": "ref_estado_civil"}).drop(columns="persona")
    ref["ref_mujer"] = (ref["ref_sexo"] == 2).astype(float)
    ref["ref_estudios_superiores"] = (ref["ref_estudios"] >= 500).astype(float)
    ref["ref_estudios_basicos"] = (ref["ref_estudios"] <= 200).astype(float)
    ref["ref_temporal"] = ref["ref_contrato"].isin([11, 12]).astype(float)
    return g.join(q, how="left").reset_index().merge(ref.drop(columns=["ref_sexo", "ref_contrato"]), on=["hogar", "año"], how="left")


def hogares(h: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    h = h.rename(columns={"HB010": "año", "HB030": "hogar"})
    d = d.rename(columns={"DB010": "año", "DB030": "hogar"})[["hogar", "año", "DB040", "DB100"]]
    x = h[["hogar", "año"]].copy()
    x["retraso_vivienda"] = retraso(h["HS011"])
    x["retraso_facturas"] = retraso(h["HS021"])
    x["retraso_prestamos"] = retraso(h["HS031"])
    x["algun_retraso"] = x[["retraso_vivienda", "retraso_facturas", "retraso_prestamos"]].max(axis=1)
    x["renta"] = h["HY020"]
    x["renta_antes_transferencias"] = h["HY022"]
    x["peso_transferencias"] = (1 - h["HY022"] / h["HY020"].where(h["HY020"] > 0)).clip(-1, 1)
    x["recibe_ayuda_familia"] = (h["HY050N"].fillna(0) > 0).astype(float)
    x["recibe_ayuda_exclusion"] = (h["HY060N"].fillna(0) > 0).astype(float)
    x["recibe_ayuda_vivienda"] = (h["HY070N"].fillna(0) > 0).astype(float)
    x["intereses_hipoteca"] = h["HY100G"]
    x["coste_vivienda_mes"] = h["HH070"]
    x["alquiler_mes"] = h["HH060"]
    x["carga_vivienda"] = (h["HH070"] * 12 / h["HY020"].where(h["HY020"] > 0)).clip(0, 3)
    x["tenencia"] = h["HH021"].map({1: "propiedad sin hipoteca", 2: "propiedad con hipoteca", 3: "alquiler de mercado",
                                    4: "alquiler reducido", 5: "cesión gratuita"})
    x["tipo_vivienda"] = h["HH010"]
    x["habitaciones"] = h["HH030"]
    x["fin_de_mes"] = h["HS120"]  # 1 con mucha dificultad ... 6 con mucha facilidad
    x["carga_prestamos"] = h["HS150"]  # 1 pesada, 2 razonable, 3 ninguna
    x["tiene_prestamos"] = h["HS150"].isin([1, 2]).astype(float)
    x["no_puede_imprevistos"] = 1 - si_no(h["HS060"])
    x["no_puede_vacaciones"] = 1 - si_no(h["HS040"])
    x["no_puede_carne"] = 1 - si_no(h["HS050"])
    x["no_puede_calefaccion"] = 1 - si_no(h["HH050"])
    x["no_puede_coche"] = (h["HS110"] == 2).astype(float)
    x["no_puede_ordenador"] = (h["HS090"] == 2).astype(float)
    x["no_puede_muebles"] = (h["HD080"] == 2).astype(float)
    x["privaciones"] = x[["no_puede_imprevistos", "no_puede_vacaciones", "no_puede_carne", "no_puede_calefaccion",
                          "no_puede_coche", "no_puede_ordenador", "no_puede_muebles"]].sum(axis=1)
    x = x.merge(d, on=["hogar", "año"], how="left").rename(columns={"DB040": "region", "DB100": "urbanizacion"})
    return x


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    d, h, r, p = leer("D"), leer("H"), leer("R"), leer("P")
    print("registros", {"D": len(d), "H": len(h), "R": len(r), "P": len(p)})
    x = hogares(h, d).merge(personas(r, p, h), on=["hogar", "año"], how="left")
    x["renta_uc"] = x["renta"] / x["unidades_consumo"]
    x["habitaciones_por_persona"] = x["habitaciones"] / x["miembros"]
    x["peso_paro"] = x["prestacion_paro"] / x["renta"].where(x["renta"] > 0)

    # Cambios respecto al año anterior, cuando el hogar ya estaba en la muestra (si no, quedan vacíos)
    prev = x[["hogar", "año", "renta", "ocupados", "parados", "fin_de_mes", "algun_retraso"]].copy()
    prev["año"] += 1
    x = x.merge(prev, on=["hogar", "año"], how="left", suffixes=("", "_ant"))
    x["cambio_renta"] = (x["renta"] / x["renta_ant"].where(x["renta_ant"] > 0) - 1).clip(-1, 3)
    x["perdio_empleo"] = (x["ocupados"] < x["ocupados_ant"]).astype(float).where(x["ocupados_ant"].notna())
    x["mas_parados"] = (x["parados"] > x["parados_ant"]).astype(float).where(x["parados_ant"].notna())
    x["empeora_fin_de_mes"] = (x["fin_de_mes"] < x["fin_de_mes_ant"]).astype(float).where(x["fin_de_mes_ant"].notna())
    x["retraso_año_anterior"] = x["algun_retraso_ant"]
    x = x.drop(columns=["renta_ant", "ocupados_ant", "parados_ant", "fin_de_mes_ant", "algun_retraso_ant"])
    x.to_csv(DATA_PROCESSED / "hogares_año.csv", index=False)

    # Transiciones t -> t+1
    sig = x[["hogar", "año", "algun_retraso", "retraso_vivienda", "retraso_facturas", "retraso_prestamos"]].copy()
    sig["año"] -= 1
    sig = sig.rename(columns=lambda c: c if c in ("hogar", "año") else c + "_sig")
    t = x.merge(sig, on=["hogar", "año"], how="inner")
    t = t[t["algun_retraso_sig"].notna() & t["algun_retraso"].notna()]
    t["nuevo_impago"] = ((t["algun_retraso"] == 0) & (t["algun_retraso_sig"] == 1)).astype(int)
    t.to_csv(DATA_PROCESSED / "transiciones.csv", index=False)
    al_dia = t[t["algun_retraso"] == 0]
    print(f"hogar-año {len(x)}, hogares {x['hogar'].nunique()}, transiciones {len(t)}")
    print(f"al día en t {len(al_dia)}, caen en impago en t+1 {al_dia['nuevo_impago'].sum()} ({al_dia['nuevo_impago'].mean():.1%})")
    print(t.groupby("año").agg(n=("hogar", "size"), retraso_t1=("algun_retraso_sig", "mean"),
                               nuevos=("nuevo_impago", "sum")).round(3).to_string())


if __name__ == "__main__":
    main()
