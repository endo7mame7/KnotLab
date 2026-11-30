"""中心線を3方向（正面 xy・上面 xz・側面 yz）から描く（形状確認用、matplotlib が必要）。

    python -m knotlab.plot --knot clinch --gou 2 --eye eye1 --out runs/clinch.png
"""
from __future__ import annotations

import argparse

import numpy as np


def plot_views(points: np.ndarray, diameter: float, eye=None, path: str = "shape.png", title: str = "",
               color_by: np.ndarray | None = None) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    plt.rcParams["font.family"] = ["IPAGothic", "Noto Sans CJK JP", "DejaVu Sans"]

    p = np.asarray(points)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    c = s / s[-1] if color_by is None else np.asarray(color_by)
    views = [("正面 (x-y)", 0, 1), ("上面 (x-z)", 0, 2), ("側面 (z-y)", 2, 1)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    # 線幅を線径に合わせる（データ座標 → ポイント）。おおよそでよい
    for ax, (name, a, b) in zip(axes, views):
        if eye is not None:
            th = np.linspace(0, 2 * np.pi, 200)
            ring = np.column_stack([np.zeros_like(th), eye.ring_radius * np.cos(th), eye.ring_radius * np.sin(th)])
            for off in (-eye.wire_radius, eye.wire_radius):
                rr = np.column_stack([np.zeros_like(th), (eye.ring_radius + off) * np.cos(th),
                                      (eye.ring_radius + off) * np.sin(th)])
                ax.plot(rr[:, a], rr[:, b], color="0.55", lw=0.8)
            ax.plot(ring[:, a], ring[:, b], color="0.75", lw=0.6, ls="--")
        seg = np.stack([p[:-1][:, [a, b]], p[1:][:, [a, b]]], axis=1)
        lc = LineCollection(seg, cmap="viridis", linewidths=2.2)
        lc.set_array(0.5 * (c[:-1] + c[1:]))
        ax.add_collection(lc)
        ax.plot(*p[0, [a, b]], "o", color="tab:red", ms=6, label="本線の引張端")
        ax.plot(*p[-1, [a, b]], "s", color="tab:orange", ms=6, label="端糸の先端")
        ax.set_title(name)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.margins(0.05)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(title + f"　（色：本線端 0 → 端糸 1、線径 {diameter} mm）")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main() -> None:
    from .knots import KNOTS
    from .lines import EYES, make_line

    ap = argparse.ArgumentParser()
    ap.add_argument("--knot", default="clinch")
    ap.add_argument("--material", default="nylon")
    ap.add_argument("--gou", type=float, default=2.0)
    ap.add_argument("--eye", default="eye1")
    ap.add_argument("--out", default="shape.png")
    a = ap.parse_args()
    line = make_line(a.material, a.gou)
    geo = KNOTS[a.knot](line, EYES[a.eye])
    print(plot_views(geo.points, geo.diameter, geo.eye, a.out, f"{a.knot} {line.slug} {a.eye}"))


if __name__ == "__main__":
    main()
