#!/usr/bin/env python3
"""Generate the MathFound3 figure set (SVG). Style: minimal, blue/orange."""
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

# 1. eps-delta band
f = lambda x: 0.5*x**2 + 0.5
a, L = 1.2, f(1.2); eps, delta = 0.35, 0.25
x = np.linspace(0.2, 2.2, 300)
fig, ax = plt.subplots()
ax.plot(x, f(x), color=BLUE, lw=2)
ax.axhspan(L-eps, L+eps, color=ORANGE, alpha=0.15)
ax.axvspan(a-delta, a+delta, color=BLUE, alpha=0.12)
for v, lab in [(L-eps, r'$L-\varepsilon$'), (L, r'$L$'), (L+eps, r'$L+\varepsilon$')]:
    ax.axhline(v, color=GRAY, lw=0.6, ls=':'); ax.text(0.22, v, lab, va='center', fontsize=9)
for v, lab in [(a-delta, r'$a-\delta$'), (a, r'$a$'), (a+delta, r'$a+\delta$')]:
    ax.axvline(v, color=GRAY, lw=0.6, ls=':'); ax.text(v, 0.32, lab, ha='center', fontsize=9)
ax.plot([a], [L], 'o', color=ORANGE, ms=5)
ax.set_xlim(0.2, 2.2); ax.set_ylim(0.3, 3)
ax.set_xticks([]); ax.set_yticks([])
save(fig, 'eps-delta')

# 2. sup-inf of a bounded set
fig, ax = plt.subplots()
pts = np.array([0.9, 1.1, 1.35, 1.5, 1.62, 1.71, 1.78, 1.83, 1.87, 1.9, 1.92])
ax.plot(pts, np.zeros_like(pts), 'o', color=BLUE, ms=6)
ax.axvline(2.0, color=ORANGE, lw=2)
ax.axvline(0.9, color=GREEN, lw=2)
ax.annotate(r'$\sup A = 2$ (not attained)', (2.0, 0.05), xytext=(1.55, 0.14),
            arrowprops=dict(arrowstyle='->', color=ORANGE), fontsize=10)
ax.annotate(r'$\inf A = \min A$', (0.9, 0.05), xytext=(0.55, 0.14),
            arrowprops=dict(arrowstyle='->', color=GREEN), fontsize=10)
ax.text(1.4, -0.12, r'$A=\{2-2^{-n}:n\geq0\}$', ha='center', fontsize=10)
ax.set_xlim(0.4, 2.4); ax.set_ylim(-0.2, 0.25); ax.axis('off')
save(fig, 'sup-inf', h=2.0)

# 3. pointwise vs uniform (x^n)
fig, ax = plt.subplots()
x = np.linspace(0, 1, 400)
for n in [1, 2, 4, 8, 20]:
    ax.plot(x, x**n, color=BLUE, alpha=0.25 + 0.13*np.log2(n+1), lw=1.5)
ax.plot([0, 1], [0, 0], color=ORANGE, lw=2)
ax.plot([1], [1], 'o', color=ORANGE, ms=5)
ax.fill_between(x, -0.12, 0.12, color=ORANGE, alpha=0.1)
ax.text(0.35, 0.17, r'$\varepsilon$-band around the limit', color=ORANGE, fontsize=9)
ax.text(0.62, 0.62, r'$x^n$', color=BLUE)
ax.set_xlim(0, 1.05); ax.set_ylim(-0.15, 1.05)
save(fig, 'pointwise-vs-uniform')

# 4. Taylor approximations of e^x at 0
fig, ax = plt.subplots()
x = np.linspace(-1.6, 1.6, 300)
ax.plot(x, np.exp(x), color=BLUE, lw=2, label=r'$e^x$')
ax.plot(x, 1 + x, color=ORANGE, lw=1.5, ls='--', label=r'$T_1$')
ax.plot(x, 1 + x + x**2/2, color=GREEN, lw=1.5, ls='-.', label=r'$T_2$')
ax.legend(frameon=False); ax.set_ylim(-0.5, 5)
save(fig, 'taylor-approx')

# 5. MVT: secant and parallel tangent
g = lambda x: np.sin(x) + 0.3*x
x = np.linspace(0.2, 2.9, 300)
fig, ax = plt.subplots()
ax.plot(x, g(x), color=BLUE, lw=2)
a_, b_ = 0.4, 2.7
ax.plot([a_, b_], [g(a_), g(b_)], color=ORANGE, lw=1.5, ls='--')
slope = (g(b_)-g(a_))/(b_-a_)
from scipy.optimize import brentq
c = brentq(lambda t: np.cos(t)+0.3-slope, a_, b_)
t = np.linspace(c-0.7, c+0.7, 10)
ax.plot(t, g(c)+slope*(t-c), color=GREEN, lw=1.5)
ax.plot([a_, b_, c], [g(a_), g(b_), g(c)], 'o', color='k', ms=4)
for p, lab in [(a_, '$a$'), (b_, '$b$'), (c, '$c$')]:
    ax.text(p, g(p)-0.22, lab, ha='center')
ax.set_xticks([]); ax.set_yticks([])
save(fig, 'mvt')

# 6. Riemann sums
h = lambda x: 1.2 + np.sin(1.4*x) * 0.7
x = np.linspace(0, 3, 300)
fig, ax = plt.subplots()
xs = np.linspace(0, 3, 13)
ax.bar(xs[:-1], h(xs[:-1] + np.diff(xs)/2), width=np.diff(xs), align='edge',
       color=BLUE, alpha=0.25, edgecolor=BLUE)
ax.plot(x, h(x), color=ORANGE, lw=2)
ax.set_xticks([0, 3]); ax.set_xticklabels(['$a$', '$b$']); ax.set_yticks([])
save(fig, 'riemann-sums')

# 7. unit balls of l1, l2, linf
fig, ax = plt.subplots()
t = np.linspace(0, 2*np.pi, 200)
ax.plot(np.cos(t), np.sin(t), color=BLUE, lw=2, label=r'$\ell^2$')
ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=ORANGE, lw=2, label=r'$\ell^1$')
ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], color=GREEN, lw=2, label=r'$\ell^\infty$')
ax.set_aspect('equal'); ax.legend(frameon=False, loc='upper right', fontsize=9)
ax.axhline(0, color=GRAY, lw=0.5); ax.axvline(0, color=GRAY, lw=0.5)
ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.4, 1.4)
save(fig, 'unit-balls', w=4.6, h=4.0)

# 8. BV step function (CDF-like)
fig, ax = plt.subplots()
xs = [0, 0.8, 1.5, 2.4, 3.2, 4]
ys = [0.1, 0.35, 0.55, 0.8, 0.95]
for i in range(len(ys)):
    ax.plot([xs[i], xs[i+1]], [ys[i], ys[i]], color=BLUE, lw=2)
    if i < len(ys)-1:
        ax.plot([xs[i+1]], [ys[i+1]], 'o', color=BLUE, ms=4)
        ax.plot([xs[i+1]], [ys[i]], 'o', mfc='white', mec=BLUE, ms=4)
        ax.plot([xs[i+1], xs[i+1]], [ys[i], ys[i+1]], color=ORANGE, lw=1, ls=':')
ax.text(2.42, 0.66, 'jump = point mass', color=ORANGE, fontsize=9)
ax.set_ylim(0, 1.05); ax.set_yticks([0, 1]); ax.set_xticks([])
save(fig, 'bv-step')

# 9. Caratheodory splitting
fig, ax = plt.subplots()
from matplotlib.patches import Ellipse, Rectangle
ax.add_patch(Rectangle((0.5, 0.3), 2.6, 1.8, fill=False, ec=BLUE, lw=2))
ax.add_patch(Ellipse((2.4, 1.2), 2.2, 1.5, fc=ORANGE, alpha=0.18, ec=ORANGE, lw=2))
ax.text(0.7, 1.95, '$A$', color=BLUE, fontsize=13)
ax.text(3.15, 1.9, '$E$', color=ORANGE, fontsize=13)
ax.text(2.25, 1.15, r'$A\cap E$', fontsize=10)
ax.text(0.85, 1.1, r'$A\cap E^{\complement}$', fontsize=10)
ax.set_xlim(0.2, 3.9); ax.set_ylim(0.1, 2.3); ax.axis('off')
save(fig, 'caratheodory-split', h=2.6)

# 10. simple function staircase approximation
fig, ax = plt.subplots()
x = np.linspace(0, 3, 400)
fx = 1 + 0.8*np.sin(1.3*x) + 0.3*x
ax.plot(x, fx, color=BLUE, lw=2, label='$f$')
levels = np.floor(fx / 0.5) * 0.5
ax.step(x, levels, color=ORANGE, lw=1.5, where='mid', label=r'simple $s_n\leq f$')
ax.legend(frameon=False, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
save(fig, 'simple-approx')

# 11. Lebesgue vs Riemann slicing
fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
x = np.linspace(0, 3, 300)
fx = 1.2 + 0.8*np.sin(1.5*x)
for a2 in (ax1, ax2):
    a2.plot(x, fx, color=BLUE, lw=2)
    a2.set_xticks([]); a2.set_yticks([])
for xv in np.linspace(0.15, 2.85, 10):
    ax1.axvline(xv, color=ORANGE, lw=0.7, alpha=0.7)
for yv in np.linspace(0.5, 1.9, 7):
    ax2.axhline(yv, color=GREEN, lw=0.7, alpha=0.7)
ax1.set_title('Riemann: slice the domain', fontsize=10)
ax2.set_title('Lebesgue: slice the range', fontsize=10)
save(fig, 'lebesgue-vs-riemann', w=6.4, h=2.8)

# 12. four fundamental subspaces (schematic)
fig, ax = plt.subplots()
ax.add_patch(Rectangle((0, 0), 1.6, 2.2, fc=BLUE, alpha=0.12, ec=BLUE))
ax.add_patch(Rectangle((2.6, 0), 1.6, 2.2, fc=ORANGE, alpha=0.12, ec=ORANGE))
ax.plot([0, 1.6], [1.1, 1.1], color=BLUE, lw=1)
ax.plot([2.6, 4.2], [1.1, 1.1], color=ORANGE, lw=1)
ax.text(0.8, 1.7, 'row space\n(dim $r$)', ha='center', fontsize=9)
ax.text(0.8, 0.45, 'null space\n(dim $n-r$)', ha='center', fontsize=9)
ax.text(3.4, 1.7, 'column space\n(dim $r$)', ha='center', fontsize=9)
ax.text(3.4, 0.45, 'left null space\n(dim $m-r$)', ha='center', fontsize=9)
ax.annotate('', xy=(2.55, 1.7), xytext=(1.65, 1.7),
            arrowprops=dict(arrowstyle='->', color='k'))
ax.text(2.1, 1.78, '$A$', ha='center', fontsize=12)
ax.annotate('', xy=(1.65, 0.45), xytext=(2.55, 0.45),
            arrowprops=dict(arrowstyle='->', color='k'))
ax.text(2.1, 0.53, '$A^T$', ha='center', fontsize=12)
ax.text(0.8, 2.3, r'$R^n$', ha='center', fontsize=11)
ax.text(3.4, 2.3, r'$R^m$', ha='center', fontsize=11)
ax.set_xlim(-0.2, 4.4); ax.set_ylim(-0.1, 2.5); ax.axis('off')
save(fig, 'four-subspaces', h=3.0)

# 13. SVD geometry: rotate-scale-rotate
fig, axes = plt.subplots(1, 3)
t = np.linspace(0, 2*np.pi, 100)
circ = np.vstack([np.cos(t), np.sin(t)])
th = np.pi/6
V = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
S = np.diag([1.6, 0.6])
U = np.array([[np.cos(0.8), -np.sin(0.8)], [np.sin(0.8), np.cos(0.8)]])
for a2, M, title in [(axes[0], np.eye(2), 'unit circle'),
                     (axes[1], S @ V.T, r'$\Sigma V^T$: rotate + scale'),
                     (axes[2], U @ S @ V.T, r'$U\Sigma V^T$: rotate again')]:
    pts = M @ circ
    a2.plot(pts[0], pts[1], color=BLUE, lw=2)
    e1, e2 = M @ np.array([1, 0]), M @ np.array([0, 1])
    a2.annotate('', xy=e1, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=ORANGE))
    a2.annotate('', xy=e2, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=GREEN))
    a2.set_aspect('equal'); a2.set_xlim(-2, 2); a2.set_ylim(-2, 2)
    a2.set_title(title, fontsize=9); a2.set_xticks([]); a2.set_yticks([])
save(fig, 'svd-geometry', w=7.4, h=2.6)

# 14. projection onto a subspace
fig, ax = plt.subplots()
ax.plot([-0.3, 3], [-0.15, 1.5], color=BLUE, lw=2)
y = np.array([1.4, 1.9])
u = np.array([3.3, 1.65]) / np.linalg.norm([3.3, 1.65])
p = (y @ u) * u
ax.annotate('', xy=y, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='k'))
ax.annotate('', xy=p, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=ORANGE))
ax.plot([y[0], p[0]], [y[1], p[1]], color=GREEN, ls='--', lw=1.5)
ax.text(y[0]+0.05, y[1]+0.05, '$y$')
ax.text(p[0]+0.08, p[1]-0.18, '$Py$', color=ORANGE)
ax.text((y[0]+p[0])/2 + 0.1, (y[1]+p[1])/2, r'$y-Py\perp M$', color=GREEN, fontsize=9)
ax.text(2.6, 1.1, '$M$', color=BLUE, fontsize=12)
ax.set_xlim(-0.4, 3.2); ax.set_ylim(-0.3, 2.3)
ax.set_aspect('equal'); ax.axis('off')
save(fig, 'projection', h=3.0)

# 15. convex function with supporting lines at a kink
fig, ax = plt.subplots()
x = np.linspace(-2, 2, 400)
fx = np.abs(x)
ax.plot(x, fx, color=BLUE, lw=2, label='$f(x)=|x|$')
for g_ in [-0.6, 0, 0.5, 1.0]:
    ax.plot(x, g_*x, color=ORANGE, lw=1, alpha=0.8)
ax.text(1.15, 0.35, r'slopes $g\in[-1,1]$: supporting lines at $0$',
        color=ORANGE, fontsize=9)
ax.set_ylim(-1.2, 2.1); ax.legend(frameon=False, fontsize=9, loc='upper center')
save(fig, 'subgradient-abs')

# 16. soft-threshold map
fig, ax = plt.subplots()
z = np.linspace(-3, 3, 400); lam = 1.0
Sz = np.sign(z) * np.maximum(np.abs(z) - lam, 0)
ax.plot(z, z, color=GRAY, lw=1, ls=':', label='identity')
ax.plot(z, Sz, color=BLUE, lw=2, label=r'$S_\lambda(z)$')
ax.axvspan(-lam, lam, color=ORANGE, alpha=0.12)
ax.text(0, 1.6, r'set to $0$', ha='center', color=ORANGE, fontsize=9)
ax.set_xlabel('$z$'); ax.legend(frameon=False, fontsize=9)
save(fig, 'soft-threshold')

# 17. CLT: standardized sum densities -> normal
fig, ax = plt.subplots()
from numpy.random import default_rng
rng = default_rng(7)
grid = np.linspace(-4, 4, 200)
for n, alpha in [(1, 0.35), (2, 0.5), (5, 0.7), (30, 1.0)]:
    s = (rng.exponential(1, (200000, n)).sum(1) - n) / np.sqrt(n)
    dens, edges = np.histogram(s, bins=80, range=(-4, 4), density=True)
    ax.plot((edges[:-1]+edges[1:])/2, dens, color=BLUE, alpha=alpha, lw=1.5,
            label=f'$n={n}$')
ax.plot(grid, np.exp(-grid**2/2)/np.sqrt(2*np.pi), color=ORANGE, lw=2, ls='--',
        label='$N(0,1)$')
ax.legend(frameon=False, fontsize=8); ax.set_yticks([])
save(fig, 'clt-densities')

# 18. tail bound comparison (Bernoulli mean, n=100)
fig, ax = plt.subplots()
eps = np.linspace(0.01, 0.35, 300); n = 100; sig2 = 0.25
cheb = np.minimum(sig2/(n*eps**2), 1)
hoef = np.minimum(2*np.exp(-2*n*eps**2), 1)
from math import erf
normal = np.array([max(2*(1-0.5*(1+erf(e*np.sqrt(n)/np.sqrt(sig2)/np.sqrt(2)))), 1e-12) for e in eps])
ax.semilogy(eps, cheb, color=GRAY, lw=1.5, label='Chebyshev')
ax.semilogy(eps, hoef, color=BLUE, lw=2, label='Hoeffding')
ax.semilogy(eps, normal, color=ORANGE, lw=1.5, ls='--', label='CLT approx')
ax.set_xlabel(r'$\varepsilon$'); ax.set_ylabel(r'bound on $P(|\bar X_n - p|\geq\varepsilon)$')
ax.legend(frameon=False, fontsize=9); ax.set_ylim(1e-8, 1.5)
save(fig, 'tail-comparison')

print('ALL FIGURES DONE')
