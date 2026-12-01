"""Generate the vector decision tree included in the report. Run from any directory."""
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "parte1"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(8.5, 6.45))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 10), ylim=(0, 8.2), aspect="auto")
ax.axis("off")
ink, teal, line = "#173d54", "#006a70", "#8399a1"


def box(x, y, w, h, bg, border):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.014,rounding_size=0.065",
                                facecolor=bg, edgecolor=border, linewidth=0.65, zorder=2))


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops={"arrowstyle": "-|>", "color": line, "lw": 1.05, "shrinkA": 0, "shrinkB": 0,
                            "mutation_scale": 8})


box(1.35, 7.48, 7.30, 0.58, ink, ink)
ax.text(5, 7.77, "Qual é a ordem mais alta e quantas funções são incógnitas?",
        fontsize=12, color="white", ha="center", va="center", weight="bold", zorder=3)
centers = [1.68, 5.00, 8.32]
ax.plot([5, 5], [7.48, 7.22], color=line, lw=1)
ax.plot([centers[0], centers[-1]], [7.22, 7.22], color=line, lw=1)
groups = [
    ("Uma função • 1ª ordem", [
        ("Separável", r"$y'=f(x)g(y)$", "Separar e integrar.", ""),
        ("Linear", r"$y'+P(x)y=Q(x)$", r"Multiplicar por $e^{\int P\,dx}$.", ""),
        ("Exata", r"$M\,dx+N\,dy=0$,  $M_y=N_x$", r"Obter $F$: $F_x=M,\;F_y=N$.", ""),
        ("Bernoulli", r"$y'+Py=Qy^n$,  $n\ne 0,1$", r"Usar $v=y^{1-n}$ e linearizar.", ""),
    ]),
    ("Uma função • 2ª ordem linear", [
        ("Constantes, homogênea", r"$ay''+by'+cy=0$,  $a\ne0$", r"Resolver $ar^2+br+c=0$.", ""),
        ("Constantes, com fonte", r"$ay''+by'+cy=g(x)$", r"Somar $y_h$ e uma particular", "obtida por variação ou ansatz."),
        ("Variáveis, ponto ordinário", r"Na forma normal, $P,Q$ e a fonte", r"são analíticos em $x_0$.", "Expandir em Taylor."),
        ("Singular regular", r"Na homogênea, $(x-x_0)P$ e", r"$(x-x_0)^2Q$ são analíticos.", "Usar Frobenius."),
    ]),
    ("Várias funções • sistema", [
        ("Linear, matriz constante", r"$\mathbf{y}'=A\mathbf{y}$; base própria:", r"combinar $e^{\lambda t}\mathbf{v}$. Sem base,", r"usar $e^{At}$ ou cadeias de Jordan."),
        ("Matriz constante, fonte", r"$\mathbf{y}'=A\mathbf{y}+\mathbf{b}(t)$", r"Exponencial de matriz e", "variação das constantes."),
        ("Matriz variável", r"$\mathbf{y}'=A(t)\mathbf{y}+\mathbf{b}(t)$", "Construir matriz fundamental", "e variar as constantes."),
    ]),
]
y_levels = [5.68, 4.20, 2.72, 1.24]
for center, (heading, entries) in zip(centers, groups):
    arrow(center, 7.22, center, 6.98)
    box(center - 1.58, 6.45, 3.16, 0.52, "#dce9e9", teal)
    ax.text(center, 6.71, heading, va="center", ha="center", fontsize=11, weight="bold", color=ink, zorder=3)
    spine = center - 1.53
    ax.plot([spine, spine], [6.45, y_levels[len(entries) - 1]], color=line, lw=1)
    for y, (title, *notes) in zip(y_levels, entries):
        left = center - 1.35
        arrow(spine, y, left - 0.015, y)
        box(left, y - 0.64, 2.89, 1.27, "#f7f9f9", "#bacbcd")
        ax.text(left + 0.09, y + 0.42, title, va="center", fontsize=9.4, weight="bold", color=teal, zorder=3)
        for i, note in enumerate(notes):
            if note:
                ax.text(left + 0.09, y + 0.10 - 0.293 * i, note, va="center", fontsize=8.8, color=ink, zorder=3)
ax.text(0.1, 0.22, "Quando as condições falham, reexaminar a forma da EDO, o domínio e o ponto de expansão.",
        fontsize=9.1, color=ink)
for name in [Path(__file__).with_name("fluxograma_edo.pdf"), OUT / "fluxograma_edo.pdf", OUT / "fluxograma_edo.png"]:
    fig.savefig(name, dpi=300, bbox_inches="tight", pad_inches=0.025)
plt.close(fig)
