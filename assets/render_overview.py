####################################################################################################
#                                        render_overview.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: The README's overview diagram (overview.png), drawn with matplotlib: the values, the    #
#          virtual world with its parts, the virtual scan, the physics, and the data that come     #
#          out. Writes overview.png beside this script, or overview_dark.png for a dark page.      #
#          Run: python render_overview.py, and python render_overview.py dark                      #
#                                                                                                  #
####################################################################################################
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# the light page's colours, or the dark page's (GitHub's own dark background behind it)
DARK = sys.argv[1:] == ["dark"]
INK, SOFT, LINE, PANEL = (("#e6edf3", "#8b949e", "#30363d", "#161b22") if DARK
                          else ("#2b2d33", "#8a8d96", "#cfcac0", "#f4f2ee"))
ACCENT, GLOW = "#e0a030", "#3d2e12" if DARK else "#fdf0d2"
PAGE, BOX, PILL, CAP = (("#0d1117", "#1c2128", "#c9d1d9", "#2d333b") if DARK
                        else ("white", "white", "#55585f", "#ece8df"))
WIDTH, HEIGHT = 161, 50                      # the drawing's units, ten to an inch
ROWS = (38.0, 24.75, 11.5)                   # the heights of the three rows

plt.rcParams.update({"font.family": "Helvetica Neue"})
fig = plt.figure(figsize=(WIDTH / 10, HEIGHT / 10), dpi=170)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH), ax.set_ylim(0, HEIGHT), ax.axis("off")


#************#
#   shapes   #
#************#
def label(x, y, text, size=11.5, color=INK, weight="bold", zorder=3):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight,
            zorder=zorder)


def rounded(x, y, w, h, radius=1.1, **style):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={radius}", **style))


def panel(x0, x1, y0, y1, title):
    rounded((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, radius=1.8, fc=PANEL, ec="none",
            zorder=0)
    label((x0 + x1) / 2, y1 - 2.5, title, size=9.5, color=SOFT)


def block(x, y, text, w, h=6.4):
    rounded(x, y, w, h, fc=BOX, ec=INK, lw=1.1, zorder=2)
    label(x, y, text)


def slanted(x, y, text, w, h=6.4, lean=1.3):
    ax.add_patch(Polygon([(x - w / 2 + lean, y + h / 2), (x + w / 2 + lean, y + h / 2),
                          (x + w / 2 - lean, y - h / 2), (x - w / 2 - lean, y - h / 2)],
                         closed=True, fc=BOX, ec=INK, lw=1.1, joinstyle="round", zorder=2))
    label(x, y, text)


#***********#
#   group   #
#***********#
def card(x0, x1, y, title, pills, per_row):
    """A group of the virtual world: its title and its parts as pills, `per_row` to a row."""
    rows = [pills[i:i + per_row] for i in range(0, len(pills), per_row)]
    h = 5.6 + 3.9 * len(rows)
    rounded((x0 + x1) / 2, y, x1 - x0, h, radius=1.3, fc=BOX, ec=LINE, lw=1.0, zorder=1)
    label((x0 + x1) / 2, y + h / 2 - 2.5, title)
    for k, row in enumerate(rows):
        widths = []
        for pill in row:                     # a pill is as wide as its text and a margin
            probe = ax.text(0, 0, pill, fontsize=9.2)
            extent = probe.get_window_extent(fig.canvas.get_renderer())
            widths.append(extent.transformed(ax.transData.inverted()).width + 2.6)
            probe.remove()
        gap = 1.5
        x = (x0 + x1) / 2 - (sum(widths) + gap * (len(row) - 1)) / 2
        cy = y + h / 2 - 6.3 - 3.9 * k
        for pill, w in zip(row, widths):
            rounded(x + w / 2, cy, w, 2.9, radius=1.45, fc=BOX, ec=SOFT, lw=0.8, zorder=2)
            label(x + w / 2, cy - 0.05, pill, size=9.2, color=PILL, weight="normal")
            x += w + gap


#***********#
#   arrow   #
#***********#
def flow(p, q, lw=1.9, dashed=False, both=False):
    """An arrow that leaves and arrives level (a straight one where the points share an x)."""
    (x0, y0), (x1, y1) = p, q
    if x0 == x1:
        path = Path([p, q], [Path.MOVETO, Path.LINETO])
    else:
        mid = (x0 + x1) / 2
        path = Path([p, (mid, y0), (mid, y1), q],
                    [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=13, lw=lw, color=ACCENT, capstyle="round",
                                 ls=(0, (3, 2)) if dashed else "-", zorder=4))


#************#
#   values   #
#************#
panel(2, 36, 17.5, 48, "VALUES")
slanted(9.6, ROWS[0], "Raw Scans", 11.6)
block(26.2, ROWS[0], "Scanner Profile", 16.4)
block(26.2, ROWS[1], "Params", 10)
slanted(19, ROWS[2], "Pulseq, Vendor Files", 22)
flow((15.8, ROWS[0]), (18, ROWS[0]))
flow((15.4, ROWS[1]), (21.2, ROWS[1]))

# the database is a cylinder: a body between two caps, the upper one shaded
x, y, w, h, cap = 9.6, ROWS[1], 11.6, 8.4, 1.9
ax.add_patch(Ellipse((x, y - h / 2 + cap / 2), w, cap, fc=BOX, ec=INK, lw=1.1, zorder=2))
ax.add_patch(Rectangle((x - w / 2 + 0.1, y - h / 2 + cap / 2), w - 0.2, h - cap, fc=BOX,
                       ec="none", zorder=2))
for side in (-1, 1):
    ax.plot([x + side * w / 2] * 2, [y - h / 2 + cap / 2, y + h / 2 - cap / 2], color=INK, lw=1.1,
            zorder=3)
ax.add_patch(Ellipse((x, y + h / 2 - cap / 2), w, cap, fc=CAP, ec=INK, lw=1.1, zorder=3))
label(x, y - cap / 2, "Database")

#*******************#
#   virtual world   #
#*******************#
panel(42, 88, 3.6, 48, "VIRTUAL WORLD")
LEFT, RIGHT = 44.5, 85.5
card(LEFT, RIGHT, ROWS[0] + 0.25, "Scanner", ["Field", "Gradients", "Receiver", "Coils"], 4)
card(LEFT, RIGHT, ROWS[1], "Brain, Phantom",
     ["Tissue", "Metabolites", "Macromolecules", "Field Maps", "Water", "Lipids"], 3)
card(LEFT, RIGHT, ROWS[2] - 0.25, "Sequences", ["Events", "Shapes", "Timings"], 3)
flow((34.4, ROWS[0]), (LEFT, ROWS[0] + 1.2))
flow((31.2, ROWS[1] + 1.2), (LEFT, ROWS[0] - 1.6))
flow((31.2, ROWS[1]), (LEFT, ROWS[1]))
flow((31.2, ROWS[1] - 1.2), (LEFT, ROWS[2] + 1.6))
flow((29.6, ROWS[2] - 1.2), (LEFT, ROWS[2] - 1.2))

#******************#
#   virtual scan   #
#******************#
rounded(101, ROWS[1], 14.5, 7.6, radius=1.3, fc=GLOW, ec=ACCENT, lw=1.6, zorder=2)
label(101, ROWS[1], "Virtual Scan")
flow((RIGHT, ROWS[0]), (93.75, ROWS[1] + 1.8))
flow((RIGHT, ROWS[1]), (93.75, ROWS[1]))
flow((RIGHT, ROWS[2]), (93.75, ROWS[1] - 1.8))
rounded(101, 9.5, 12, 5.4, radius=2.7, fc=BOX, ec=INK, lw=1.0, ls=(0, (4, 2.5)), zorder=2)
label(101, 9.5, "Console")
flow((101, 12.4), (101, ROWS[1] - 4.0), lw=1.3, dashed=True, both=True)

#*************#
#   physics   #
#*************#
panel(113.5, 143.4, 12.25, 37.25, "PHYSICS")
block(121.2, 27.6, "Spins", 10.4)
block(121.2, 18.9, "Backend", 10.4)
block(136.6, 23.25, "Engine", 9.6)
flow((108.25, ROWS[1]), (113.5, ROWS[1]))
flow((126.4, 27.6), (131.8, 24.4))
flow((126.4, 18.9), (131.8, 22.1))

#**********#
#   data   #
#**********#
rounded(153.2, 23.25, 13.6, 6.4, radius=0.5, fc=BOX, ec=INK, lw=1.1, zorder=2)
for side in (-1, 1):
    ax.plot([153.2 + side * 5.9] * 2, [23.25 - 3.2, 23.25 + 3.2], color=INK, lw=1.1, zorder=3)
label(153.2, 23.25, "NIfTI-MRS+", size=10.5)
flow((141.4, 23.25), (146.4, 23.25))

fig.savefig(os.path.join(HERE, "overview_dark.png" if DARK else "overview.png"), facecolor=PAGE)
