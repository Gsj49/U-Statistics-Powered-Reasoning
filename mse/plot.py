"""Checkpoint- or estimation-batch-level boxplots from CPU replay."""
from pathlib import Path

import numpy as np


def render(result, records, output, *, level="checkpoint", absolute=False, plot_settings=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, FuncFormatter

    plot_settings = plot_settings or {}
    names = result["methods"]
    bs = sorted({cell["B_e"] for cell in result["cells"]})
    gs = sorted({cell["G_e"] for cell in result["cells"]})
    colors = [result["rules"][name].get("color", f"C{i}") for i, name in enumerate(names)]
    labels = [result["rules"][name].get("label", name) for name in names]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "mathtext.fontset": "dejavuserif", "font.size": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(len(bs), len(gs), figsize=(max(5, 2.6 * len(gs)), max(3, 1.52 * len(bs) + 1)), squeeze=False)
    fig.subplots_adjust(left=.065, right=.994, bottom=.05, top=.87, wspace=.33, hspace=.15)
    handles = [Patch(facecolor=matplotlib.colors.to_rgba(c, .2), edgecolor=c, label=label)
               for c, label in zip(colors, labels)]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(names), 4), frameon=False)
    fig.legend(handles=[Line2D([], [], color="#222222", label="Median"),
                        Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                               markeredgecolor="#555555", label="Mean")],
               loc="upper center", bbox_to_anchor=(.5, .947), ncol=2, frameon=False)
    fig.text(.009, .45, "Gradient MSE" if absolute else "Relative excess MSE (%)", rotation=90, va="center")
    columns = [result["evaluated_methods"].index(name) for name in names]
    field = "mean_mse" if absolute else "relative_excess_percent"
    limits = {}
    for i, b in enumerate(bs):
        pos = axes[i, 0].get_position()
        fig.text(.037, (pos.y0 + pos.y1) / 2, rf"$b={b}$", rotation=90, va="center", ha="center")
        for j, g in enumerate(gs):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(rf"$g={g}$", pad=9)
            if level == "checkpoint":
                cells = [cell for cell in result["cells"] if cell["B_e"] == b and cell["G_e"] == g]
                values = np.array([[cell[field][name] for name in names] for cell in cells])
            else:
                mask = (records["B_e"] == b) & (records["G_e"] == g)
                values = records["mse" if absolute else "relative_excess_percent"][mask][:, columns]
            if not len(values):
                ax.set_visible(False)
                continue
            ax.set_yscale("symlog", base=10, linthresh=plot_settings.get("linthresh", 5.),
                          linscale=plot_settings.get("linscale", .8))
            transform = ax.yaxis.get_transform()
            vmin, vmax = float(values.min()), float(values.max())
            tlo, thi = transform.transform([min(0., vmin), max(vmax, 1e-12)])
            pad = .07 * max(thi - tlo, 1e-12)
            lo, hi = map(float, transform.inverted().transform([tlo - pad, thi + pad]))
            key = f"B{b}G{g}"
            saved = plot_settings.get("axis_limits", {}).get(key)
            if saved and not absolute:
                lo, hi = min(lo, saved[0]), max(hi, saved[1])
            ax.set_ylim(lo, hi)
            if hi <= 5:
                ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0, hi)
            elif hi <= 10:
                ticks = [0, 2, 4, 6, 8, 10]
            elif hi <= 25:
                ticks = [0, 5, 10, 20]
            elif hi <= 70:
                ticks = [0, 5, 10, 20, 50]
            else:
                ticks = [0, 5, 20, 50, 100, 200]
                while ticks[-1] < hi:
                    ticks.append(ticks[-1] * 5)
            negative = [-x for x in ticks if x > 0] if lo < 0 else []
            ax.set_yticks(sorted(x for x in [*negative, *ticks] if lo <= x <= hi))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.minorticks_off()
            ax.axhline(0, color="#555555", linestyle=(0, (3, 2.5)), linewidth=.85)
            ax.grid(axis="y", color="#E7E7E7", linewidth=.5)
            ax.set_axisbelow(True)
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=8, length=2.5, pad=2)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color("#AAAAAA")
            jitter = .075 * np.sin(np.arange(len(values)) * 2.399963229728653)
            for k, color in enumerate(colors):
                ax.scatter(k + 1 + .20 + jitter, values[:, k], s=8 if level == "checkpoint" else 3,
                           color=color, edgecolors="none", alpha=.55 if level == "checkpoint" else .2, zorder=2)
            boxes = ax.boxplot(values, positions=np.arange(1, len(names) + 1) - .13, widths=.30,
                               patch_artist=True, showfliers=False, manage_ticks=False, zorder=3,
                               medianprops=dict(color="#222222", linewidth=1.4, zorder=6))
            for k, color in enumerate(colors):
                boxes["boxes"][k].set(facecolor=matplotlib.colors.to_rgba(color, .20), edgecolor=color, linewidth=.8)
                for line in boxes["whiskers"][2*k:2*k+2] + boxes["caps"][2*k:2*k+2]:
                    line.set(color=color, linewidth=.7)
                boxes["medians"][k].set_path_effects([pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()])
                ax.plot(k + 1 - .13, values[:, k].mean(), linestyle="none", marker="o", markersize=3.8,
                        markerfacecolor="white", markeredgecolor=color, markeredgewidth=.9, zorder=8)
            ax.set_xlim(.45, len(names) + .55)
            ax.set_ylim(lo, hi)
            limits[key] = [lo, hi]
    output = Path(output)
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix("." + extension), dpi=200, facecolor="white")
    plt.close(fig)
    return limits
