"""Gráficas del proyecto. Naranja = impago o modelo final, azul = el resto, gris = reglas y referencias."""
import json

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, FIGURES, REPORTS
from models import CAMPEON
from style import ACCENT, BLUE, GREY, INK, MUTED, plt

FIN_DE_MES = {1: "Con mucha\ndificultad", 2: "Con\ndificultad", 3: "Con cierta\ndificultad", 4: "Con cierta\nfacilidad",
              5: "Con\nfacilidad", 6: "Con mucha\nfacilidad"}


def pct(x, d=0):
    return f"{x * 100:.{d}f} %".replace(".", ",")


def eur(x):
    return f"{x:+,.0f} €".replace(",", ".").replace("-", "−")


def contexto() -> None:
    h = pd.read_csv(DATA_PROCESSED / "hogares_año.csv")
    t = pd.read_csv(DATA_PROCESSED / "transiciones.csv")
    al_dia = t[t["algun_retraso"] == 0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    # Sobre todos los hogares. Quien no tiene hipoteca, alquiler o préstamos cuenta como sin retraso en ese pago
    serie = h[["año", "algun_retraso", "retraso_facturas", "retraso_vivienda", "retraso_prestamos"]].fillna(0).groupby("año").mean()
    for col, color, nombre in [("algun_retraso", ACCENT, "Algún retraso"), ("retraso_facturas", BLUE, "Facturas"),
                               ("retraso_vivienda", MUTED, "Hipoteca o alquiler"), ("retraso_prestamos", GREY, "Préstamos y plazos")]:
        axes[0].plot(serie.index, serie[col] * 100, marker="o", color=color, lw=2.2 if col == "algun_retraso" else 1.5, label=nombre)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("% de hogares de la muestra")
    axes[0].set_title("Hogares con retrasos en algún pago, 2019-2025")
    axes[0].legend(frameon=False, ncol=2, loc="lower left")
    tn = al_dia.groupby("tenencia")["nuevo_impago"].mean().sort_values()
    axes[1].barh(tn.index, tn * 100, color=[ACCENT if v == tn.max() else BLUE for v in tn])
    for i, v in enumerate(tn):
        axes[1].text(v * 100 + 0.2, i, pct(v, 1), va="center")
    axes[1].set_xlabel("% que cae en impago al año siguiente")
    axes[1].set_title("Hogares al día que dejan de pagar al año siguiente")
    axes[1].set_xlim(0, tn.max() * 135)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_contexto.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    fm = al_dia.groupby("fin_de_mes")["nuevo_impago"].mean()
    axes[0].bar([FIN_DE_MES[int(k)] for k in fm.index], fm * 100, color=[ACCENT if k <= 2 else BLUE for k in fm.index])
    for i, v in enumerate(fm):
        axes[0].text(i, v * 100 + 0.3, pct(v, 1), ha="center")
    axes[0].set_ylabel("% que cae en impago al año siguiente")
    axes[0].set_title("Cómo dice el hogar que llega a fin de mes")
    pa = al_dia.assign(p=al_dia["parados"].clip(upper=2)).groupby("p")["nuevo_impago"].mean()
    axes[1].bar(["Nadie", "Una\npersona", "Dos o\nmás"], pa * 100, color=[BLUE, ACCENT, ACCENT])
    for i, v in enumerate(pa):
        axes[1].text(i, v * 100 + 0.3, pct(v, 1), ha="center")
    axes[1].set_title("Personas en paro en el hogar")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_fin_de_mes_y_paro.png")
    plt.close(fig)


def modelos() -> None:
    comp = pd.read_csv(REPORTS / "comparacion_modelos.csv")
    tr = json.loads((REPORTS / "trampas_validacion.json").read_text(encoding="utf-8"))
    c = comp[comp["conjunto"] == "prueba 2024-2025"].copy()
    c["corto"] = c["modelo"].str.replace("Regla, ", "Regla: ", regex=False).str.replace("Regla: ", "", regex=False)
    c = c.sort_values("ROC_AUC")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    colores = [ACCENT if m == CAMPEON else (GREY if m.startswith("Regla") else BLUE) for m in c["modelo"]]
    axes[0].barh(c["corto"], c["ROC_AUC"], color=colores)
    for i, (a, p) in enumerate(zip(c["ROC_AUC"], c["PR_AUC"])):
        axes[0].text(a + 0.005, i, f"{a:.3f}".replace(".", ",") + f"  (PR-AUC {p:.2f})".replace(".", ","), va="center")
    axes[0].set_xlim(0.5, 0.92)
    axes[0].set_xlabel("ROC-AUC en la prueba 2024-2025")
    axes[0].set_title("Modelos frente a las reglas de siempre")
    lab = ["Honesto", "Validación\naleatoria", "Con hogares\nya en impago"]
    vals = [tr["honesto"]["ROC_AUC"], tr["validación aleatoria"]["ROC_AUC"], tr["con hogares que ya están en impago"]["ROC_AUC"]]
    axes[1].bar(lab, vals, color=[ACCENT, BLUE, GREY])
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.01, f"{v:.2f}".replace(".", ","), ha="center")
    axes[1].set_ylim(0.5, 1)
    axes[1].set_ylabel("ROC-AUC (validación cruzada)")
    axes[1].set_title("Lo bueno que parecería con trampas")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_modelos.png")
    plt.close(fig)


def captura() -> None:
    cv = pd.read_csv(REPORTS / "curva_captura.csv")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(cv["pct_contactado"] * 100, cv["modelo"] * 100, color=ACCENT, lw=2.5, label="Modelo")
    ax.plot(cv["pct_contactado"] * 100, cv["fin de mes"] * 100, color=BLUE, lw=1.6, label="Regla, llega a fin de mes con dificultad")
    ax.plot(cv["pct_contactado"] * 100, cv["umbral de pobreza"] * 100, color=MUTED, lw=1.6, label="Regla, renta bajo el umbral de pobreza")
    ax.plot(cv["pct_contactado"] * 100, cv["azar"] * 100, color=GREY, lw=1.2, ls="--", label="Al azar")
    for k in (10, 20):
        v = cv.loc[np.isclose(cv["pct_contactado"], k / 100), "modelo"].iloc[0]
        ax.annotate(pct(v), (k, v * 100), xytext=(k + 3, v * 100 - 7), color=ACCENT, fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 0.8})
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("% de hogares al día que se contactan, de mayor a menor riesgo")
    ax.set_ylabel("% de los futuros impagos que se alcanzan")
    ax.set_title("A cuántos de los que van a dejar de pagar se llega")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIGURES / "04_curva_captura.png")
    plt.close(fig)


def importancia() -> None:
    imp = pd.read_csv(REPORTS / "importancia.csv", index_col=0)
    top = imp.sort_values("logistica", ascending=False).head(12)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    axes[0].barh(top["nombre"], top["logistica"] / top["logistica"].max(), color=ACCENT)
    axes[0].set_title("Modelo final, regresión logística")
    axes[1].barh(top["nombre"], top["lightgbm"] / imp["lightgbm"].max(), color=BLUE)
    axes[1].set_title("Comprobación con LightGBM")
    for ax in axes:
        ax.set_xlabel("Peso relativo en la predicción (SHAP medio)")
        ax.set_xlim(0, 1.1)
    fig.tight_layout()
    fig.savefig(FIGURES / "05_importancia.png")
    plt.close(fig)


def efectos() -> None:
    e = pd.read_csv(REPORTS / "efectos.csv")
    titulos = {"fin_de_mes": "Llega a fin de mes (1 mucha dificultad, 6 mucha facilidad)", "carga_vivienda": "Peso del coste de la vivienda en la renta",
               "renta_uc": "Renta por unidad de consumo", "parados": "Personas en paro", "tenencia": "Régimen de la vivienda",
               "retraso_año_anterior": "Retraso en algún pago el año anterior"}
    orden = {"fin_de_mes": ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"], "parados": ["nadie", "una persona", "dos o más"],
             "retraso_año_anterior": ["no", "sin dato", "sí"]}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (var, titulo) in zip(axes.ravel(), titulos.items()):
        s = e[e["variable"] == var].set_index("tramo")
        if var in orden:
            s = s.loc[[o for o in orden[var] if o in s.index]]
        if var == "tenencia":
            s = s.sort_values("impago_real")
        labels = [x.replace(".0", "") for x in s.index]
        x = np.arange(len(s))
        ax.bar(x, s["impago_real"] * 100, color=BLUE, width=0.62, label="Impago real en 2025")
        ax.plot(x, s["riesgo_predicho"] * 100, color=ACCENT, marker="o", lw=2, label="Riesgo que predijo el modelo")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25 if var in ("tenencia", "renta_uc") else 0, ha="right" if var in ("tenencia", "renta_uc") else "center", fontsize=9)
        ax.set_title(titulo, fontsize=10.5)
        ax.set_ylabel("%")
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_efectos.png")
    plt.close(fig)


def negocio() -> None:
    b = pd.read_csv(REPORTS / "beneficio.csv")
    r = json.loads((REPORTS / "negocio_resumen.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for col, color, nombre in [("modelo", ACCENT, "Modelo"), ("fin de mes", BLUE, "Regla, fin de mes"), ("azar", GREY, "Al azar")]:
        axes[0].plot(b["pct_contactado"] * 100, b[col] / 1000, color=color, lw=2.4 if col == "modelo" else 1.5, label=nombre)
    axes[0].axhline(0, color=INK, lw=0.8)
    k = r["pct_contacto_optimo"] * 100
    axes[0].annotate(f"Óptimo, contactar al {k:.0f} %\n{eur(r['beneficio_optimo'])} al año", (k, r["beneficio_optimo"] / 1000),
                     xytext=(k + 12, r["beneficio_optimo"] / 1000 - 60), color=ACCENT, fontweight="bold",
                     arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 0.8})
    axes[0].set_xlim(0, 60)
    axes[0].set_ylim(-400, 450)
    axes[0].set_xlabel("% de clientes al día que se contactan")
    axes[0].set_ylabel("Beneficio neto, miles de € al año")
    axes[0].set_title("Programa de prevención en una cartera de 100.000 hogares")
    axes[0].legend(frameon=False, loc="lower left")
    eq = r["equilibrio_perdida_x_eficacia_eur"]["top10"]
    nombres = {"modelo": "Modelo", "fin de mes": "Regla, fin de mes", "umbral de pobreza": "Regla, umbral de pobreza", "azar": "Al azar"}
    keys = ["modelo", "fin de mes", "umbral de pobreza", "azar"]
    axes[1].barh([nombres[k] for k in keys][::-1], [eq[k] for k in keys][::-1], color=[GREY, MUTED, BLUE, ACCENT])
    for i, v in enumerate([eq[k] for k in keys][::-1]):
        axes[1].text(v + 8, i, f"{v:.0f} €", va="center")
    axes[1].set_xlim(0, 620)
    axes[1].set_xlabel("€ que hay que evitar por cada impago alcanzado")
    axes[1].set_title("Cuándo sale a cuenta contactar al 10 %")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_negocio.png")
    plt.close(fig)

    cal = pd.read_csv(REPORTS / "calibracion.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(cal))
    ax.bar(x, cal["impago_real"] * 100, color=BLUE, width=0.62, label="Impago real en 2025")
    ax.plot(x, cal["riesgo_predicho"] * 100, color=ACCENT, marker="o", lw=2, label="Riesgo predicho")
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in cal["decil"]])
    ax.set_xlabel("Decil de riesgo (1 el más bajo, 10 el más alto)")
    ax.set_ylabel("%")
    ax.set_title("Lo que predice el modelo se cumple")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIGURES / "08_calibracion.png")
    plt.close(fig)

    g = pd.read_csv(REPORTS / "rendimiento_por_grupo.csv")
    cm = g[g["tipo"] == "comunidad"].sort_values("ROC_AUC")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(cm["grupo"], cm["ROC_AUC"], color=BLUE)
    ax.axvline(0.79, color=ACCENT, lw=1.5)
    ax.text(0.792, -0.6, "España, 0,79", color=ACCENT)
    ax.set_xlim(0.6, 0.9)
    ax.set_xlabel("ROC-AUC en la prueba 2024-2025")
    ax.set_title("El modelo funciona en todas las comunidades")
    fig.savefig(FIGURES / "09_por_comunidad.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    contexto()
    modelos()
    captura()
    importancia()
    efectos()
    negocio()


if __name__ == "__main__":
    main()
