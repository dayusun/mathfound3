# Figures for the expanded Part 0 (beginner-level calculus and linear algebra).
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

BLUE, ORANGE, GRAY, GREEN = "#3b6fb6", "#e0762e", "#8a8a8a", "#4d9a4d"
OUT = __file__.rsplit("/", 1)[0]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)


# --- secant lines approaching the tangent -----------------------------------
def secant_tangent():
    f = lambda x: 0.5 * x ** 2 + 0.3
    fp = lambda x: x
    a = 1.0
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    xs = np.linspace(-0.2, 3.0, 400)
    ax.plot(xs, f(xs), color=BLUE, lw=2, zorder=3, label="$f$")

    for h, alpha in zip((1.6, 0.9, 0.4), (0.35, 0.55, 0.8)):
        b = a + h
        m = (f(b) - f(a)) / h
        xl = np.array([-0.15, 3.0])
        ax.plot(xl, f(a) + m * (xl - a), color=GRAY, lw=1.1, alpha=alpha, zorder=2)
        ax.plot([b], [f(b)], "o", color=GRAY, ms=5, alpha=alpha, zorder=4)
        ax.annotate(f"$h={h}$", (b, f(b)), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color=GRAY)

    xl = np.array([-0.15, 3.0])
    ax.plot(xl, f(a) + fp(a) * (xl - a), color=ORANGE, lw=2, zorder=5)
    ax.plot([a], [f(a)], "o", color=ORANGE, ms=6, zorder=6)
    ax.annotate("tangent: slope $f'(x)$", (2.75, f(a) + fp(a) * (2.75 - a)),
                textcoords="offset points", xytext=(-4, -16),
                fontsize=9, color=ORANGE, ha="right")
    ax.annotate("$(x,f(x))$", (a, f(a)), textcoords="offset points",
                xytext=(-52, 4), fontsize=9)
    ax.set_xlim(-0.25, 3.05)
    ax.set_ylim(0, 5.2)
    ax.set_xticks([])
    ax.set_yticks([])
    clean(ax)
    save(fig, "secant-tangent.svg")


# --- Riemann rectangles, coarse then fine -----------------------------------
def riemann_rectangles():
    f = lambda x: 0.6 + 1.6 * x - 0.55 * x ** 2
    a, b = 0.2, 2.6
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, n in zip(axes, (4, 16)):
        edges = np.linspace(a, b, n + 1)
        w = edges[1] - edges[0]
        mids = edges[:-1] + w / 2
        ax.bar(mids, f(mids), width=w, align="center", color=BLUE,
               alpha=0.22, edgecolor=BLUE, lw=0.8, zorder=2)
        xs = np.linspace(a - 0.15, b + 0.15, 400)
        ax.plot(xs, f(xs), color=ORANGE, lw=2, zorder=3)
        ax.set_title(f"$n={n}$ rectangles", fontsize=10)
        ax.set_xticks([a, b])
        ax.set_xticklabels(["$a$", "$b$"])
        ax.set_yticks([])
        ax.set_ylim(0, 2.3)
        clean(ax)
    save(fig, "riemann-rectangles.svg")


# --- Taylor polynomials of e^x of degrees 1,2,3 -----------------------------
def taylor_degrees():
    xs = np.linspace(-2.2, 1.8, 400)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(xs, np.exp(xs), color=BLUE, lw=2.4, zorder=5, label="$e^x$")
    polys = [(1, 1 + xs, ORANGE), (2, 1 + xs + xs ** 2 / 2, GREEN),
             (3, 1 + xs + xs ** 2 / 2 + xs ** 3 / 6, GRAY)]
    for d, y, c in polys:
        ax.plot(xs, y, color=c, lw=1.5, ls="--", zorder=4, label=f"$T_{d}$")
    ax.plot([0], [1], "o", color="black", ms=4, zorder=6)
    ax.set_ylim(-1.2, 6.2)
    ax.set_xlim(-2.25, 1.85)
    ax.axhline(0, color=GRAY, lw=0.7)
    ax.axvline(0, color=GRAY, lw=0.7)
    ax.set_xticks([-2, -1, 0, 1])
    ax.set_yticks([0, 2, 4, 6])
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    clean(ax)
    save(fig, "taylor-degrees.svg")


# --- vector addition and scalar multiples -----------------------------------
def vector_add():
    x = np.array([2.0, 1.0])
    y = np.array([1.0, 2.2])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))

    ax = axes[0]
    for v, c, lab in ((x, BLUE, "$x$"), (y, GREEN, "$y$"), (x + y, ORANGE, "$x+y$")):
        ax.annotate("", xy=v, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.annotate(lab, v, textcoords="offset points", xytext=(6, 4),
                    fontsize=10, color=c)
    ax.plot([x[0], (x + y)[0]], [x[1], (x + y)[1]], color=GRAY, lw=1, ls=":")
    ax.plot([y[0], (x + y)[0]], [y[1], (x + y)[1]], color=GRAY, lw=1, ls=":")
    ax.set_title("addition: parallelogram rule", fontsize=10)
    ax.set_xlim(-0.4, 3.6)
    ax.set_ylim(-0.4, 3.8)

    ax = axes[1]
    for v, c, lab, off in ((2 * x, GREEN, "$2x$", (8, 2)), (x, BLUE, "$x$", (2, 10)),
                           (-x, ORANGE, "$-x$", (-16, -12))):
        ax.annotate("", xy=v, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.annotate(lab, v, textcoords="offset points", xytext=off,
                    fontsize=10, color=c)
    ax.set_title("scalar multiples", fontsize=10)
    ax.set_xlim(-3.0, 5.0)
    ax.set_ylim(-1.6, 2.6)

    for ax in axes:
        ax.axhline(0, color=GRAY, lw=0.7)
        ax.axvline(0, color=GRAY, lw=0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "vector-add.svg")


# --- determinant as area scaling --------------------------------------------
def det_area():
    A = np.array([[2.0, 1.0], [0.5, 1.5]])
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    img = unit @ A.T
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))

    axes[0].add_patch(Polygon(unit, closed=True, fc=BLUE, alpha=0.22, ec=BLUE, lw=1.8))
    axes[0].text(0.5, 0.5, "area $1$", ha="center", va="center", fontsize=10)
    axes[0].set_title("unit square", fontsize=10)
    axes[0].set_xlim(-0.5, 3.4)
    axes[0].set_ylim(-0.5, 2.9)

    axes[1].add_patch(Polygon(img, closed=True, fc=ORANGE, alpha=0.22, ec=ORANGE, lw=1.8))
    c = img.mean(axis=0)
    axes[1].text(c[0], c[1], r"area $|\det A|$", ha="center", va="center", fontsize=10)
    axes[1].set_title("image under $A$", fontsize=10)
    axes[1].set_xlim(-0.5, 3.4)
    axes[1].set_ylim(-0.5, 2.9)

    for ax in axes:
        ax.axhline(0, color=GRAY, lw=0.7)
        ax.axvline(0, color=GRAY, lw=0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "det-area.svg")


if __name__ == "__main__":
    secant_tangent()
    riemann_rectangles()
    taylor_degrees()
    vector_add()
    det_area()
