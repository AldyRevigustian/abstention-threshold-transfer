# -*- coding: utf-8 -*-
"""Data for Fig. 2 (breaches against coverage), with a draw.io version.

Every number comes from the paper: the run 4 constant-alpha frontier, the rows
of Table I, and the coverage of the labeled budgets.

Run:     python scripts/gen_drawio_frontier.py
"""
import io
import os

OUT = 'fig_frontier.drawio'

BLUE = '#1F5484'
RED = '#9B2D30'
GREY = '#6E6E6E'
LIGHT = '#D7DEE7'
INK = '#222222'
FONT = 'fontFamily=Times New Roman;'

# Run 4 frontier: (coverage, breaches out of 1980), shrinking alpha by c <= 1,
# the frozen threshold at c = 1, then c > 1.
FRONTIER = [(0.207, 8), (0.256, 31), (0.299, 67), (0.330, 104), (0.359, 154),
            (0.447, 414), (0.586, 938), (0.597, 981), (0.608, 1027), (0.638, 1161)]
FROZEN = (0.586, 938)

# Frontiers of runs 1 to 3, drawn thin behind run 4 (Section IV-B lists them).
OTHER_RUNS = [
    [(0.207, 8), (0.256, 35), (0.299, 68), (0.330, 106), (0.359, 155), (0.409, 275),
     (0.447, 423), (0.481, 562), (0.526, 690), (0.586, 944), (0.597, 981),
     (0.608, 1031), (0.637, 1174)],                                   # run 1
    [(0.207, 7), (0.330, 99), (0.447, 415), (0.586, 940)],            # run 2
    [(0.207, 9), (0.256, 29), (0.298, 61), (0.330, 98), (0.358, 143),
     (0.447, 395), (0.586, 930)],                                     # run 3
]

# Corrections table: (coverage, breaches, family, hollow)
POINTS = [
    (0.597, 967, 'prev', False),   # prevalence, estimated (run 1)
    (0.446, 431, 'prev', False),   # prevalence, CP bound (run 3)
    (0.587, 968, 'prev', True),    # prevalence, true pi (run 1)
    (0.531, 671, 'prev', True),    # gated prevalence, post hoc (run 1)
    (0.484, 646, 'cov', False),    # coverage-anchored (run 2)
    (0.160, 73, 'cov', False),     # coverage-anchored + DKW (run 2)
    (0.432, 420, 'cov', False),    # conservative maximum (run 2)
    (0.559, 915, 'rw', False),     # reweighted, marginal (run 4)
    (0.576, 902, 'rw', False),     # reweighted, negative class (run 4)
    (0.555, 731, 'rw', True),      # reweighted, negative class, true pi (run 4)
]

# Labelled recalibration, run 4: (labels n, pooled coverage), zero breaches each.
BUDGETS = [(25, 0.471), (50, 0.530), (100, 0.565), (200, 0.582)]

_uid = [10]


def nid():
    _uid[0] += 1
    return 'f%d' % _uid[0]


def esc(s):
    return (s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
             .replace('"', '&quot;'))


def shape(style, x, y, w, h, value=''):
    return ('        <mxCell id="%s" value="%s" style="%s" vertex="1" parent="1">\n'
            '          <mxGeometry x="%.2f" y="%.2f" width="%.2f" height="%.2f" as="geometry" />\n'
            '        </mxCell>\n' % (nid(), esc(value), style, x, y, w, h))


def line(x1, y1, x2, y2, stroke, sw=1.0, dashed=False):
    d = 'dashed=1;dashPattern=6 4;' if dashed else 'dashed=0;'
    return ('        <mxCell id="%s" value="" style="endArrow=none;html=1;strokeColor=%s;'
            'strokeWidth=%g;%s" edge="1" parent="1">\n'
            '          <mxGeometry relative="1" as="geometry">\n'
            '            <mxPoint x="%.2f" y="%.2f" as="sourcePoint" />\n'
            '            <mxPoint x="%.2f" y="%.2f" as="targetPoint" />\n'
            '          </mxGeometry>\n'
            '        </mxCell>\n' % (nid(), stroke, sw, d, x1, y1, x2, y2))


def text(x, y, w, h, s, size, color=INK, align='center', rotation=0):
    st = ('text;html=1;strokeColor=none;fillColor=none;align=%s;verticalAlign=middle;'
          'whiteSpace=wrap;fontSize=%d;fontColor=%s;%s' % (align, size, color, FONT))
    if rotation:
        st += 'rotation=%d;' % rotation
    return shape(st, x, y, w, h, s)


def marker(kind, cx, cy, r, color, hollow=False):
    fill = '#FFFFFF' if hollow else color
    base = 'html=1;fillColor=%s;strokeColor=%s;strokeWidth=1.4;' % (fill, color)
    if kind == 'prev':
        return shape('triangle;direction=north;' + base, cx - r, cy - r, 2 * r, 2 * r)
    if kind == 'cov':
        return shape('rhombus;' + base, cx - r * 1.1, cy - r * 1.1, 2.2 * r, 2.2 * r)
    if kind == 'rw':
        return shape('ellipse;' + base, cx - r * 0.9, cy - r * 0.9, 1.8 * r, 1.8 * r)
    if kind == 'budget':
        return shape('rounded=0;' + base, cx - r * 0.8, cy - r * 0.8, 1.6 * r, 1.6 * r)
    return shape('ellipse;' + base, cx - r, cy - r, 2 * r, 2 * r)


class Axes(object):
    def __init__(self, x0, y0, w, h, xlo, xhi, ylo, yhi):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.xlo, self.xhi, self.ylo, self.yhi = xlo, xhi, ylo, yhi

    def px(self, x):
        return self.x0 + (x - self.xlo) / float(self.xhi - self.xlo) * self.w

    def py(self, y):
        return self.y0 + self.h - (y - self.ylo) / float(self.yhi - self.ylo) * self.h


def build():
    W, H = 640, 380
    ax = Axes(84, 10, 536, 278, 0.15, 0.65, -45, 1200)
    s = ('<mxfile host="app.diagrams.net" type="device">\n'
         '  <diagram name="breaches against coverage">\n'
         '    <mxGraphModel dx="1000" dy="700" grid="0" gridSize="10" guides="1" '
         'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
         'pageWidth="%d" pageHeight="%d" math="0" shadow="0" background="#ffffff">\n'
         '      <root>\n'
         '        <mxCell id="0" />\n'
         '        <mxCell id="1" parent="0" />\n' % (W, H))

    xt = [0.2, 0.3, 0.4, 0.5, 0.6]
    yt = [0, 300, 600, 900, 1200]
    for t in yt:
        s += line(ax.x0, ax.py(t), ax.x0 + ax.w, ax.py(t), LIGHT, 1)
    for t in xt:
        s += line(ax.px(t), ax.y0, ax.px(t), ax.y0 + ax.h, LIGHT, 1)
    s += line(ax.x0, ax.y0 + ax.h, ax.x0 + ax.w, ax.y0 + ax.h, GREY, 1.3)
    s += line(ax.x0, ax.y0, ax.x0, ax.y0 + ax.h, GREY, 1.3)
    for t in xt:
        s += line(ax.px(t), ax.y0 + ax.h, ax.px(t), ax.y0 + ax.h + 5, GREY, 1.3)
        s += text(ax.px(t) - 30, ax.y0 + ax.h + 7, 60, 18, '%.1f' % t, 17, GREY)
    for t in yt:
        s += line(ax.x0 - 5, ax.py(t), ax.x0, ax.py(t), GREY, 1.3)
        s += text(ax.x0 - 62, ax.py(t) - 9, 54, 18, '%d' % t, 17, GREY, 'right')

    # frontiers of the other runs, thin and behind
    for run in OTHER_RUNS:
        q = [(ax.px(a), ax.py(b)) for a, b in run]
        for i in range(len(q) - 1):
            s += line(q[i][0], q[i][1], q[i + 1][0], q[i + 1][1], '#B4B4B4', 1.0)

    # frontier
    pts = [(ax.px(a), ax.py(b)) for a, b in FRONTIER]
    for i in range(len(pts) - 1):
        s += line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], GREY, 2.0)
    for x, y in pts:
        s += shape('ellipse;html=1;fillColor=%s;strokeColor=%s;' % (GREY, GREY), x - 3, y - 3, 6, 6)
    fx, fy = ax.px(FROZEN[0]), ax.py(FROZEN[1])
    s += shape('ellipse;html=1;fillColor=#FFFFFF;strokeColor=%s;strokeWidth=2;' % INK,
               fx - 6.5, fy - 6.5, 13, 13)
    # label below the curve, where the plot is empty
    s += line(fx + 3, fy + 6, ax.px(0.606), ax.py(560), INK, 1)
    s += text(ax.px(0.572), ax.py(560), 74, 40, 'frozen<br>threshold', 17, INK, 'center')

    # corrections, oracles and the post-hoc gate
    for a, b, fam, hol in POINTS:
        s += marker(fam, ax.px(a), ax.py(b), 7, RED, hol)

    # labelled budgets
    for n, cov in BUDGETS:
        s += marker('budget', ax.px(cov), ax.py(0), 7, BLUE)
    s += text(ax.px(0.471) - 20, ax.py(0) - 30, 40, 18, '25', 16, BLUE)
    s += text(ax.px(0.582) - 20, ax.py(0) - 30, 40, 18, '200', 16, BLUE)

    # legend, upper left where the plot is empty
    lx, ly, lw, row = ax.x0 + 10, ax.y0 + 8, 290, 23
    entries = [('line', 'shrinking \u03b1 (frontier)'),
               ('prev', 'prevalence rescaling'),
               ('cov', 'coverage anchoring'),
               ('rw', 'reweighting'),
               ('hollow', 'true prevalence or post-hoc gate'),
               ('budget', 'recalibration, 25 to 200 labels')]
    s += shape('rounded=0;html=1;fillColor=#FFFFFF;strokeColor=%s;' % LIGHT,
               lx, ly, lw, 12 + row * len(entries))
    for i, (kind, label) in enumerate(entries):
        cy = ly + 6 + row * i + row / 2.0
        mx = lx + 20
        if kind == 'line':
            s += line(mx - 12, cy, mx + 12, cy, GREY, 2.0)
            s += shape('ellipse;html=1;fillColor=%s;strokeColor=%s;' % (GREY, GREY), mx - 3, cy - 3, 6, 6)
        elif kind == 'hollow':
            s += marker('prev', mx - 8, cy, 6.5, RED, True)
            s += marker('rw', mx + 8, cy, 6.5, RED, True)
        elif kind == 'budget':
            s += marker('budget', mx, cy, 6.5, BLUE)
        else:
            s += marker(kind, mx, cy, 6.5, RED)
        s += text(lx + 40, cy - 10, lw - 46, 20, label, 16, INK, 'left')

    s += text(ax.x0, ax.y0 + ax.h + 30, ax.w, 20, 'coverage (share of queries answered)', 18, INK)
    s += text(-80, ax.y0 + ax.h / 2.0 - 10, 200, 20, 'breaches (of 1980)', 18, INK,
              'center', rotation=-90)
    s += ('      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n')
    io.open(OUT, 'w', encoding='utf-8', newline='').write(s)
    return OUT


if __name__ == '__main__':
    p = build()
    print(p, io.open(p, encoding='utf-8').read().count('<mxCell'), 'cells')
