"""Tiny matplotlib helpers. Every plot is written as PNG next to metrics.json."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def line_plot(path, series, xlabel, ylabel, title, logx=False, logy=False):
    """series: {label: (xs, ys)}"""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, label=label, linewidth=1.8, marker="o" if len(xs) < 12 else None)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bar_plot(path, labels, values, ylabel, title):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.bar(labels, values, color="#4C72B0")
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:,.3g}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
