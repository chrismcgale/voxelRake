"""One style for all figures: white background, serif text, thin black axes, Okabe-Ito colours."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "docs" / "images"
RESULTS = ROOT / "docs" / "results"
PAGE = 7.16  # width of a full figure [inch]

# One fixed colour and one label for each implementation in all figures.
COLOUR = {"native": "#0072B2", "cub": "#D55E00", "cpu": "#009E73"}
LABEL = {"native": "native", "cub": "CUB", "cpu": "CPU, 1 thread"}
GREY = "#7f7f7f"
LIGHT = "#d9d9d9"
DARK_BLUE = "#08306b"


def apply() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "lines.linewidth": 0.9,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "svg.fonttype": "path",  # the reader does not need the font
            "svg.hashsalt": "figures",  # the same data gives the same file
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    path = IMAGES / name
    options = {"metadata": {"Date": None}} if path.suffix == ".svg" else {"dpi": 200}
    fig.savefig(path, **options)
    plt.close(fig)
    print(path.relative_to(ROOT))
