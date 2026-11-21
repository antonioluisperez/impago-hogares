"""Estilo común de las gráficas."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1F2933"
MUTED = "#9AA5B1"
ACCENT = "#E07A1F"   # infravalorado / dinero sobre la mesa
BLUE = "#3D5A80"     # sobrevalorado
GREY = "#C9CED6"     # en mercado
ESTADO_COLOR = {"infravalorado": ACCENT, "en mercado": GREY, "sobrevalorado": BLUE}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E9ED", "grid.linewidth": 0.8,
})
