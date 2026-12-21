"""Common, publication-style figure settings for all notebooks."""
import matplotlib as mpl
import matplotlib.pyplot as plt

CT_COLOR, MR_COLOR = "#2a6f97", "#c8553d"
MOD_COLORS = {"CT": CT_COLOR, "MR": MR_COLOR}
COLL_COLORS = {"CMB-OV": "#6a4c93", "CMB-CRC": "#2d936c"}
MODEL_COLORS = ["#264653", "#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51", "#9c6644", "#6d597a"]


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10.5,
        "font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-",
        "legend.frameon": False, "figure.constrained_layout.use": False,
    })


def save(fig, path, show=True):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
