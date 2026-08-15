#!/usr/bin/env python3
"""MathFound3 figure set, batch 2 (SVG)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).parent
BLUE, ORANGE, GRAY, GREEN = '#3b6fb6', '#e0762e', '#8a8a8a', '#4d9a4d'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'svg.fonttype': 'none',
                     'figure.autolayout': True})

def save(fig, name, w=5.2, h=3.4):
    fig.set_size_inches(w, h)
    fig.savefig(OUT / f'{name}.svg', format='svg')
    plt.close(fig)
    print(name)

# 1. eigen-action: symmetric A maps circle to ellipse, eigvecs invariant
A = np.array([[2.0, 0.6], [0.6, 1.0]])
w_, V_ = np.linalg.eigh(A)
t = np.linspace(0, 2*np.pi, 200)
circ = np.vstack([np.cos(t), np.sin(t)])
ell = A @ circ
fig, ax = plt.subplots()
ax.plot(circ[0], circ[1], color=GRAY, lw=1.2, ls=':')
ax.plot(ell[0], ell[1], color=BLUE, lw=2)
for i, c in [(1, ORANGE), (0, GREEN)]:
    v = V_[:, i]
    ax.annotate('', xy=w_[i]*v, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=c, lw=2))
    ax.annotate('', xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=c, lw=1, alpha=0.45))
ax.text(1.45, 1.35, r'$\lambda_1 v_1$', color=ORANGE)
ax.text(-1.15, 0.9, r'$\lambda_2 v_2$', color=GREEN)
ax.set_aspect('equal'); ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.1, 2.1)
ax.set_xticks([]); ax.set_yticks([])
save(fig, 'eigen-action', w=5.0, h=3.8)

# 2. gradient descent on elongated quadratic
fig, ax = plt.subplots()
xg, yg = np.meshgrid(np.linspace(-2.2, 2.2, 200), np.linspace(-1.4, 1.4, 200))
F = 0.5*(xg**2 + 8*yg**2)
ax.contour(xg, yg, F, levels=10, colors=GRAY, linewidths=0.6)
x = np.array([-2.0, 1.2]); pts = [x.copy()]; eta = 0.11
for _ in range(14):
    x = x - eta*np.array([x[0], 8*x[1]])
    pts.append(x.copy())
P = np.array(pts)
ax.plot(P[:, 0], P[:, 1], 'o-', color=ORANGE, ms=3, lw=1.5)
ax.plot([0], [0], '*', color=BLUE, ms=12)
ax.set_xticks([]); ax.set_yticks([])
save(fig, 'gradient-descent')

# 3. Banach fixed point cobweb (g(x)=cos x)
fig, ax = plt.subplots()
x = np.linspace(0, 1.4, 200)
ax.plot(x, np.cos(x), color=BLUE, lw=2, label=r'$g(x)=\cos x$')
ax.plot(x, x, color=GRAY, lw=1, ls=':')
x0 = 0.1
for _ in range(7):
    x1 = np.cos(x0)
    ax.plot([x0, x0], [x0, x1], color=ORANGE, lw=1)
    ax.plot([x0, x1], [x1, x1], color=ORANGE, lw=1)
    x0 = x1
ax.plot([0.739], [0.739], 'o', color=GREEN, ms=6)
ax.text(0.76, 0.68, 'fixed point', color=GREEN, fontsize=9)
ax.legend(frameon=False, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
save(fig, 'banach-cobweb')

# 4. MCT staircase: f_n increasing to f
fig, ax = plt.subplots()
x = np.linspace(0, 3, 400)
f = 1.5*(1 - np.exp(-x))
for n, a in [(1, 0.3), (2, 0.5), (4, 0.75)]:
    ax.plot(x, f*(1 - 1/(n+1)), color=BLUE, alpha=a, lw=1.5)
ax.plot(x, f, color=ORANGE, lw=2)
ax.text(2.5, 1.42, '$f$', color=ORANGE)
ax.text(2.5, 0.95, r'$f_n\uparrow f$', color=BLUE)
ax.set_xticks([]); ax.set_yticks([])
save(fig, 'mct-staircase')

# 5. Fatou: escaping bump
fig, ax = plt.subplots()
x = np.linspace(0, 6, 600)
for n, a in [(0, 0.9), (1.6, 0.6), (3.2, 0.35)]:
    ax.fill_between(x, 0, np.exp(-((x-1-n)/0.3)**2), color=BLUE, alpha=a)
ax.annotate('', xy=(5.4, 0.5), xytext=(3.4, 0.5),
            arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2))
ax.text(4.4, 0.56, 'mass escapes', color=ORANGE, ha='center', fontsize=10)
ax.text(0.6, 1.02, r'$f_n$', color=BLUE)
ax.set_ylim(0, 1.15); ax.set_xticks([]); ax.set_yticks([])
save(fig, 'fatou-escaping-bump', h=2.6)

# 6. conditional expectation on a partition
fig, ax = plt.subplots()
x = np.linspace(0, 1, 400)
f = 0.6 + 0.35*np.sin(6*x) + 0.4*x
ax.plot(x, f, color=BLUE, lw=2, label='$Y$')
edges = [0, 0.25, 0.5, 0.75, 1.0]
for i in range(4):
    m = f[(x >= edges[i]) & (x < edges[i+1])].mean()
    ax.plot([edges[i], edges[i+1]], [m, m], color=ORANGE, lw=2.5)
    ax.axvline(edges[i+1], color=GRAY, lw=0.5, ls=':')
ax.text(0.62, 1.32, r'$E[Y\,|\,G]$: average on each cell', color=ORANGE, fontsize=9)
ax.legend(frameon=False, fontsize=9, loc='lower right')
ax.set_xticks(edges); ax.set_xticklabels(['0', '', '', '', '1']); ax.set_yticks([])
save(fig, 'conditional-partition')

# 7. martingale (random walk) paths
fig, ax = plt.subplots()
rng = np.random.default_rng(11)
for _ in range(6):
    steps = rng.choice([-1, 1], 60)
    ax.plot(np.arange(61), np.concatenate([[0], steps.cumsum()]), lw=1.2,
            color=BLUE, alpha=0.55)
ax.axhline(0, color=ORANGE, lw=1.5, ls='--')
ax.text(45, 0.8, r'$E[X_{n+1}|F_n]=X_n$', color=ORANGE, fontsize=10)
ax.set_xlabel('$n$'); ax.set_yticks([])
save(fig, 'martingale-paths')

# 8. Wasserstein transport between two densities
fig, ax = plt.subplots()
x = np.linspace(-4, 6, 500)
p = np.exp(-(x+1.5)**2/0.8)/np.sqrt(0.8*np.pi)
q = 0.5*np.exp(-(x-2.5)**2/1.6)/np.sqrt(1.6*np.pi) + 0.5*np.exp(-(x-4)**2/0.5)/np.sqrt(0.5*np.pi)
ax.fill_between(x, 0, p, color=BLUE, alpha=0.35)
ax.fill_between(x, 0, q, color=GREEN, alpha=0.35)
ax.text(-1.5, 0.66, '$P$', color=BLUE, ha='center')
ax.text(3.2, 0.5, '$Q$', color=GREEN, ha='center')
for x0, x1 in [(-2.3, 1.9), (-1.5, 2.9), (-0.7, 4.0)]:
    ax.annotate('', xy=(x1, 0.1), xytext=(x0, 0.1),
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.2,
                                connectionstyle='arc3,rad=-0.25'))
ax.text(0.7, 0.32, 'transported mass', color=ORANGE, fontsize=9, ha='center')
ax.set_yticks([]); ax.set_xticks([])
save(fig, 'wasserstein-transport', h=2.8)

# 9. delta method: local linearization propagates a distribution
fig, ax = plt.subplots()
x = np.linspace(0.2, 3.2, 300)
g = np.log(x)
mu = 1.6
ax.plot(x, g, color=BLUE, lw=2, label='$g$')
ax.plot(x, np.log(mu) + (x-mu)/mu, color=ORANGE, lw=1.5, ls='--',
        label='tangent at $\\mu$')
xs = np.linspace(mu-0.55, mu+0.55, 100)
ax.fill_between(xs, -1.3, -1.3 + 0.5*np.exp(-((xs-mu)/0.18)**2), color=GREEN, alpha=0.5)
ys = np.log(mu) + (xs-mu)/mu
ax.fill_betweenx(ys, 0.2, 0.2 + 0.4*np.exp(-((xs-mu)/0.18)**2), color=GREEN, alpha=0.5)
ax.plot([mu], [np.log(mu)], 'o', color='k', ms=4)
ax.legend(frameon=False, fontsize=9, loc='lower right')
ax.set_xticks([mu]); ax.set_xticklabels([r'$\mu$']); ax.set_yticks([])
ax.set_ylim(-1.4, 1.4)
save(fig, 'delta-method')

# 10. KKT geometry
fig, ax = plt.subplots()
xg, yg = np.meshgrid(np.linspace(-0.6, 2.6, 200), np.linspace(-0.6, 2.6, 200))
F = (xg-2)**2 + (yg-2)**2
ax.contour(xg, yg, F, levels=8, colors=GRAY, linewidths=0.6)
t = np.linspace(0, np.pi/2, 100)
ax.plot(np.cos(t), np.sin(t), color=BLUE, lw=2)
ax.fill_between(np.cos(t), 0, np.sin(t), color=BLUE, alpha=0.08)
xstar = np.array([np.cos(np.pi/4), np.sin(np.pi/4)])
ax.plot(*xstar, 'o', color='k', ms=5)
ax.annotate('', xy=xstar + 0.55*(np.array([2, 2])-xstar)/np.linalg.norm(np.array([2, 2])-xstar),
            xytext=xstar, arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2))
ax.annotate('', xy=xstar + 0.5*xstar/np.linalg.norm(xstar), xytext=xstar,
            arrowprops=dict(arrowstyle='->', color=GREEN, lw=2))
ax.text(1.28, 1.05, r'$-\nabla f$', color=ORANGE)
ax.text(0.98, 1.45, r'$\nabla g$', color=GREEN)
ax.text(0.25, 0.25, 'feasible', color=BLUE, fontsize=9)
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
save(fig, 'kkt-geometry', w=4.8, h=4.0)

# 11. Cantor diagonal
fig, ax = plt.subplots()
digits = [['1', '4', '1', '5', '9'], ['2', '7', '1', '8', '2'],
          ['3', '3', '3', '3', '3'], ['1', '6', '1', '8', '0'],
          ['5', '5', '5', '5', '5']]
for i in range(5):
    ax.text(-0.9, -i, f'$x_{{{i+1}}}=0.$', ha='right', va='center', fontsize=11)
    for j in range(5):
        box = (i == j)
        ax.text(j*0.7, -i, digits[i][j], ha='center', va='center', fontsize=13,
                color=ORANGE if box else 'k',
                bbox=dict(boxstyle='square,pad=0.25', ec=ORANGE, fc='none') if box else None)
ax.text(1.4, -5.2, 'change every boxed digit → a number missing from the list',
        ha='center', fontsize=10, color=ORANGE)
ax.set_xlim(-2.5, 4); ax.set_ylim(-5.8, 0.8); ax.axis('off')
save(fig, 'cantor-diagonal', h=3.2)

# 12. Gram-Schmidt
fig, ax = plt.subplots()
v1 = np.array([2.0, 0.6]); v2 = np.array([0.9, 1.7])
q1 = v1/np.linalg.norm(v1)
proj = (v2 @ q1)*q1
u2 = v2 - proj
q2 = u2/np.linalg.norm(u2)
for v, c, lab in [(v1, GRAY, '$v_1$'), (v2, GRAY, '$v_2$'),
                  (q1, BLUE, '$q_1$'), (q2, GREEN, '$q_2$')]:
    ax.annotate('', xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=c, lw=2))
    ax.text(*(v*1.08), lab, color=c)
ax.plot([v2[0], proj[0]], [v2[1], proj[1]], color=ORANGE, ls='--', lw=1.2)
ax.text(*(proj*1.02 + [0.03, -0.16]), r'proj onto $q_1$', color=ORANGE, fontsize=9)
ax.set_aspect('equal'); ax.set_xlim(-0.4, 2.4); ax.set_ylim(-0.4, 2.1)
ax.set_xticks([]); ax.set_yticks([])
save(fig, 'gram-schmidt', w=4.8, h=3.8)

print('BATCH2 DONE')
