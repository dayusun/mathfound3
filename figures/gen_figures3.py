# Book-structure dependency diagram for the preface.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GRAY, GREEN = "#3b6fb6", "#e0762e", "#8a8a8a", "#4d9a4d"

# (key, x, y, title, subtitle, facecolor, edgecolor)
parts = {
    "P0":  (0.0,  0.0, "Part 0",   "Calculus & linear algebra\n(undergraduate start)", "#fdf6dd", "#e0b400"),
    "PI":  (2.2,  1.2, "Part I",   "Mathematical language\n& basic analysis", "#e8f0fb", BLUE),
    "PIV": (2.2, -1.2, "Part IV",  "Linear algebra:\ngeometry & decompositions", "#e8f0fb", BLUE),
    "PII": (4.4,  1.9, "Part II",  "Topology &\nmetric spaces", "#e8f0fb", BLUE),
    "PIII":(4.4,  0.5, "Part III", "Measure &\nintegration", "#e8f0fb", BLUE),
    "PV":  (4.4, -1.2, "Part V",   "Functional analysis:\nfinite to infinite dim.", "#e8f0fb", BLUE),
    "PVI": (6.6,  0.5, "Part VI",  "Probability on\nmeasure spaces", "#eaf6ea", GREEN),
    "PVII":(6.6, -1.6, "Part VII", "Convex analysis &\noptimization (optional)", "#f5f5f5", GRAY),
}

edges = [
    ("P0", "PI", BLUE, "-"), ("P0", "PIV", BLUE, "-"),
    ("PI", "PII", BLUE, "-"), ("PI", "PIII", BLUE, "-"),
    ("PII", "PIII", BLUE, "-"),
    ("PIV", "PV", BLUE, "-"), ("PII", "PV", BLUE, "-"), ("PIII", "PV", BLUE, "-"),
    ("PIII", "PVI", GREEN, "-"), ("PV", "PVI", GREEN, "-"),
    ("PIV", "PVII", GRAY, "--"), ("PI", "PVII", GRAY, "--"),
]

W, H = 1.7, 0.85
fig, ax = plt.subplots(figsize=(9.5, 5.2))

for key, (x, y, title, sub, fc, ec) in parts.items():
    box = FancyBboxPatch((x - W / 2, y - H / 2), W, H,
                         boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.6, zorder=3)
    ax.add_patch(box)
    ax.text(x, y + 0.17, title, ha="center", va="center",
            fontsize=11, fontweight="bold", zorder=4)
    ax.text(x, y - 0.15, sub, ha="center", va="center", fontsize=7.4, zorder=4)

def anchor(a, b):
    (xa, ya), (xb, yb) = parts[a][:2], parts[b][:2]
    # leave from the right edge, arrive at the left edge
    return (xa + W / 2 + 0.08, ya), (xb - W / 2 - 0.08, yb)

for a, b, color, style in edges:
    p, q = anchor(a, b)
    arr = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13,
                          lw=1.4, color=color, linestyle=style, zorder=2,
                          connectionstyle="arc3,rad=0.08", alpha=0.85)
    ax.add_patch(arr)

ax.text(6.6, 1.35, "destination:\nasymptotic statistics", ha="center",
        fontsize=8, style="italic", color=GREEN)

ax.set_xlim(-1.2, 7.9)
ax.set_ylim(-2.4, 2.6)
ax.axis("off")
fig.tight_layout()
fig.savefig("book-structure.svg", bbox_inches="tight")
print("wrote book-structure.svg")
