"""Rutas, constantes y supuestos del proyecto. Los supuestos de negocio están todos aquí, a la vista."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Encuesta de Condiciones de Vida (INE), ficheros longitudinales base 2013.
# Cada fichero sigue a los hogares hasta 4 años seguidos. Se usan varios periodos para tener más transiciones.
INE_BASE = "https://www.ine.es/ftp/microdatos/ecv/ecv_b2013"
PERIODOS = ["2019-2022", "2020-2023", "2021-2024", "2022-2025"]

RANDOM_STATE = 42
N_FOLDS = 5
AÑO_TEST = 2024  # transición 2024 -> 2025, la más reciente, se reserva como prueba temporal

# --- Supuestos para traducir el modelo a euros (programa de prevención de impagos) ---
# Escenario de una entidad (banco, financiera o comercializadora) que contacta a sus clientes de mayor riesgo
# antes de que dejen de pagar y les ofrece un plan de pagos.
COSTE_CONTACTO = 25.0        # € por hogar contactado (llamada, gestión y análisis del caso)
EFICACIA_PREVENCION = 0.30   # parte de los impagos que se evitan en los hogares contactados que iban a caer
PERDIDA_POR_IMPAGO = 900.0   # € que pierde la entidad por cada hogar que cae en impago (recobro, quita y coste financiero)
