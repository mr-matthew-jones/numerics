#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Measure how fast each normal method converges, and draw the charts and tables in docs/convergence.md.

    python3 tools/convergence/run_convergence.py              # build in build/convergence, measure, draw
    python3 tools/convergence/run_convergence.py --sequences Lattice Pmj   # measure these, keep the others
    python3 tools/convergence/run_convergence.py --draw-only  # redraw from the saved results
    python3 tools/convergence/run_convergence.py --check      # exit 1 if a chart or table is out of date

Measuring takes about half a minute after the first build, which downloads OpenQMC. Run it on an idle machine, because it also times
each method. It writes docs/data/convergence.json. Drawing needs only Python: it writes the charts,
docs/images/convergence-*.svg, and the tables between the "generated" comments in docs/convergence.md.

The methods are in tests/numerics/support/normal_methods.hpp, and the signals in normal_signals.hpp beside it.
"""
import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
import run_benchmarks  # noqa: E402  (machine() and compiler())

DATA = os.path.join(ROOT, 'docs', 'data', 'convergence.json')
PAGE = os.path.join(ROOT, 'docs', 'convergence.md')
IMAGES = os.path.join(ROOT, 'docs', 'images')

# Each method: its label, and its CSS class in the charts. The colour is how points reach the
# normal distribution, and a dashed line is the classical mapping.
METHODS = {
    'InverseCDF': ('Inverse CDF', 'inverse'),
    'ConcentricModified': ('Concentric, modified', 'concentric'),
    'ConcentricClassical': ('Concentric, classical', 'concentric dash'),
    'PolarModified': ('Rejection, modified', 'polar'),
    'PolarClassical': ('Rejection, classical', 'polar dash'),
    'BoxMuller': ('Box–Muller', 'boxmuller'),
}
RANDOM = ('Independent random points', 'random')

# OpenQMC's sequences. The first is the one that the charts and tables of single signals use.
SEQUENCES = {
    'Sobol': 'Sobol',
    'Lattice': 'Lattice',
    'Pmj': 'PMJ',
    'SobolBlueNoise': 'Sobol, blue noise',
    'LatticeBlueNoise': 'Lattice, blue noise',
    'PmjBlueNoise': 'PMJ, blue noise',
}
MAIN = 'Sobol'

NEITHER = ['Rotated gradient', 'Rotated stripes', 'Rotated edge', 'Rotated crease', 'Off-centre spot', 'Zone plate']
FAVOURING = ['Horizontal gradient', 'Vertical edge', 'Centred spot', 'Centred disc']
TABLE_LOG2 = 10       # the tables give the error at 2^10 pairs
SLOPE_FROM_LOG2 = 6   # and the slope from 2^6 pairs up
BUDGET_US = 20        # and the error for this much time

CSS = """
.bg{fill:#fff}.ink{fill:#191919}.mute{fill:#666}.grid{stroke:#e3e3e3}.axis{stroke:#b5b5b5}
text{font:13px system-ui,-apple-system,"Segoe UI",sans-serif}.title{font-weight:600;font-size:15px}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.dash{stroke-dasharray:6 5}
.dots{fill:none;stroke-linecap:round}
.inverse{stroke:#00a07f}.concentric{stroke:#257de0}.polar{stroke:#e8622a}.boxmuller{stroke:#6a4ce2}.random{stroke:#8a8a8a;stroke-width:1.5}
.inner{stroke:#257de0}.edge{stroke:#e8622a}
@media(prefers-color-scheme:dark){
.bg{fill:#191919}.ink{fill:#efefef}.mute{fill:#9c9c9c}.grid{stroke:#303030}.axis{stroke:#555}
.inverse{stroke:#00a888}.concentric{stroke:#338ced}.polar{stroke:#e76624}.boxmuller{stroke:#9887ef}
.inner{stroke:#338ced}.edge{stroke:#e76624}}
"""


def measure(build_dir, sequences):
    subprocess.run(['cmake', '-S', ROOT, '-B', build_dir, '-DCMAKE_BUILD_TYPE=Release', '-DMMJ_NUMERICS_TEST_OPENQMC=ON'],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['cmake', '--build', build_dir, '--config', 'Release', '--target', 'mmj_numerics_convergence'], check=True)
    name = 'mmj_numerics_convergence' + ('.exe' if os.name == 'nt' else '')
    program = next(p for p in (os.path.join(build_dir, d, name) for d in ('', 'Release')) if os.path.exists(p))
    text = subprocess.run([program, *sequences], check=True, capture_output=True, text=True, encoding='utf-8').stdout
    new = json.loads(text)   # fails here, before the old results are replaced, if the program's output is bad
    meta = {'date': datetime.date.today().strftime('%-d %b %Y'), 'compiler': run_benchmarks.compiler(build_dir),
            'machine': run_benchmarks.machine()}
    if len(sequences) < len(SEQUENCES):
        with open(DATA, encoding='utf-8') as f:
            old = json.load(f)
        if [old['signals'], old['first_log2'], old['randomisations']] != [new['signals'], new['first_log2'], new['randomisations']]:
            sys.exit('The signals have changed since the saved results, so measure every sequence.')
        for key in ('times', 'errors', 'blurred'):
            new[key] = {q: {**old[key], **new[key]}[q] for q in SEQUENCES}
    assert set(new['errors']) == set(SEQUENCES) and all(set(e) == set(METHODS) for e in new['errors'].values())
    with open(DATA, 'w', encoding='utf-8') as f:
        f.write(compact({'meta': meta, **new}) + '\n')


def compact(value, depth=0):
    """JSON with one line for each signal or method, so that a change is easy to read."""
    nested = isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values())
    if depth < 4 and nested:
        pad = '\n' + ' ' * (depth + 1)
        return '{' + ','.join(f'{pad}{json.dumps(k)}: {compact(v, depth + 1)}' for k, v in value.items()) + '}'
    return json.dumps(value, ensure_ascii=False)


# ---- numbers ----

def series(data, sequence, method, signal):
    """The (error, standard error) at each number of pairs. No method means independent random points."""
    return data['errors'][sequence][method][signal] if method else data['random']['errors'][signal]


def error(data, method, signal, log2=TABLE_LOG2, sequence=MAIN):
    return series(data, sequence, method, signal)[log2 - data['first_log2']]


def error_at(data, method, signal, pairs):
    """The error at any number of pairs, along the straight lines of the log-log chart."""
    x = math.log2(pairs)
    last = data['first_log2'] + len(series(data, MAIN, method, signal)) - 1
    k = min(max(math.floor(x), data['first_log2']), last - 1)
    a, b = (math.log(error(data, method, signal, i)[0]) for i in (k, k + 1))
    return math.exp(a + (b - a) * (x - k))


def slope(data, method, signal):
    """The least-squares slope of log error against log pairs: −0.5 for independent random points."""
    pts = [(k + data['first_log2'], math.log2(v)) for k, (v, _) in enumerate(series(data, MAIN, method, signal))
           if k + data['first_log2'] >= SLOPE_FROM_LOG2]
    mx, my = (sum(p[i] for p in pts) / len(pts) for i in (0, 1))
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def fair_signals(data):
    return [s['name'] for s in data['signals'] if s['favours'] == 'neither']


def geomean(values):
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


def minus(text):
    return text.replace('-', '−')


# ---- tables ----

def table(head, rows):
    lines = ['| ' + ' | '.join(head) + ' |', '|---|' + '---:|' * (len(head) - 1)]
    return '\n'.join(lines + ['| ' + ' | '.join(r) + ' |' for r in rows])


def summary_table(data):
    names = fair_signals(data)
    rows = []
    for m, (label, _) in METHODS.items():
        ns = data['times'][MAIN]
        gain = geomean(error(data, None, s)[0] / error(data, m, s)[0] for s in names)
        timed = geomean(error_at(data, None, s, BUDGET_US * 1e3 / ns['InverseCDF']) / error_at(data, m, s, BUDGET_US * 1e3 / ns[m])
                        for s in names)
        rows.append([label, f'{gain:.1f}×', f'{timed:.1f}×', f'{ns[m]:.0f} ns', f'{data["random_times"][m]:.0f} ns'])
    return table(['Method', f'Less error, {1 << TABLE_LOG2:,} pairs', f'Less error, {BUDGET_US} µs', 'Time per pair, Sobol',
                  'Time per pair, fast random generator'], rows)


def sequence_table(data):
    names = fair_signals(data)
    rows = [[label, *(f'{geomean(error(data, None, s)[0] / error(data, m, s, sequence=q)[0] for s in names):.1f}×' for m in METHODS)]
            for q, label in SEQUENCES.items()]
    return table(['Sequence', *(label for label, _ in METHODS.values())], rows)


def blurred_table(data):
    names = fair_signals(data)
    rows = [[label, *(f'{geomean(data["random"]["blurred"][s] / data["blurred"][q][m][s] for s in names):.1f}×' for m in METHODS)]
            for q, label in SEQUENCES.items()]
    return table(['Sequence', *(label for label, _ in METHODS.values())], rows)


def comparison_table(data):
    """On how many signals one method beats another by more than two standard errors, the reverse, and neither."""
    def count(q, a, b, names):
        wins = [0, 0, 0]
        for s in names:
            (x, dx), (y, dy) = (error(data, m, s, sequence=q) for m in (a, b))
            wins[1 if abs(x - y) <= 2 * math.hypot(dx, dy) else 0 if x < y else 2] += 1
        return ' / '.join(map(str, wins))
    every = [s['name'] for s in data['signals']]
    rows = [[label, count(q, 'ConcentricModified', 'ConcentricClassical', every), count(q, 'PolarModified', 'PolarClassical', every),
             count(q, 'InverseCDF', 'ConcentricModified', fair_signals(data))] for q, label in SEQUENCES.items()]
    return table(['Sequence', 'Concentric: modified / tie / classical', 'Rejection: modified / tie / classical',
                  'Inverse CDF / tie / concentric, modified'], rows)


def signal_table(data, favours):
    rows = []
    for s in data['signals']:
        if s['favours'] not in favours:
            continue
        values = {m: error(data, m, s['name']) for m in METHODS}
        best, best_se = min(values.values())
        base = error(data, None, s['name'])[0]
        cells = []
        for v, se in values.values():
            text = f'{base / v:.1f}×' if base / v < 99.5 else f'{base / v:.0f}×'
            cells.append(f'**{text}**' if v - best <= 2 * math.hypot(se, best_se) else text)
        rows.append([f'{s["name"]}: {s["formula"].replace("|", chr(92) + "|")}', *cells])
    return table(['Signal', *(label for label, _ in METHODS.values())], rows)


def slope_table(data):
    rows = [[s['name'], *(minus(f'{slope(data, m, s["name"]):.2f}') for m in [*METHODS, None])] for s in data['signals']]
    return table(['Signal', *(label for label, _ in METHODS.values()), 'Independent random points'], rows)


def spacing_table(data):
    rows = [[label, f'{data["points"][m]["nearest_min"]:.2f}', f'{data["points"][m]["nearest_median"]:.2f}']
            for m, (label, _) in METHODS.items()]
    return table(['Method', 'Smallest distance', 'Median distance'], rows)


# ---- charts ----

def svg(width, height, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" role="img" aria-label="{title}">\n'
            f'<title>{title}</title>\n<style>{CSS}</style>\n<rect class="bg" width="{width}" height="{height:.0f}"/>\n'
            + '\n'.join(body) + '\n</svg>\n')


def legend(entries, width, top):
    out, x, y = [], 16, top
    for label, css in entries:
        w = 46 + 7.4 * len(label)
        if x + w > width:
            x, y = 16, y + 22
        out.append(f'<path class="line {css}" d="M{x},{y}h26"/><text class="ink" x="{x + 33}" y="{y + 4.5}">{label}</text>')
        x += w + 8
    return out, y + 16


def signal_panels(data, signals, against_time):
    """{title: {method: [(pairs or µs, error)]}}, one panel for each signal."""
    return {signal: {m: [((1 << (k + data['first_log2'])) * (data['times'][MAIN][m] / 1e3 if against_time else 1), e)
                         for k, (e, _) in enumerate(series(data, MAIN, m, signal))]
                     for m in [*METHODS, *([] if against_time else [None])]} for signal in signals}


def sequence_panels(data):
    """The same with one panel for each sequence, and the geometric mean of the error over the fair signals."""
    names = fair_signals(data)
    return {label: {m: [(1 << (k + data['first_log2']), geomean(series(data, q, m, s)[k][0] for s in names))
                        for k in range(len(series(data, q, m, names[0])))]
                    for m in [*METHODS, None]} for q, label in SEQUENCES.items()}


def line_chart(panels, against_time, measure='RMS error'):
    """Small multiples of error against pairs, or against time, both on log scales."""
    styles = {**METHODS, None: RANDOM}
    drawn = list(next(iter(panels.values())))
    W, cols, gap, L, B, T = 760, 2, 20, 48, 40, 34
    pw, ph = (W - gap) / cols, 250
    body, top = legend([styles[m] for m in drawn], W, 20)
    for i, (title, lines) in enumerate(panels.items()):
        x0, y0 = (i % cols) * (pw + gap), top + (i // cols) * ph
        xs, ys = ([p[j] for pts in lines.values() for p in pts] for j in (0, 1))
        xa, xb = math.log10(min(xs)), math.log10(max(xs))
        ya, yb = math.log10(min(ys)) - 0.08, math.log10(max(ys)) + 0.08
        X = lambda v: x0 + L + (pw - L - 8) * (math.log10(v) - xa) / (xb - xa)
        Y = lambda v: y0 + T + (ph - T - B) * (yb - math.log10(v)) / (yb - ya)
        body.append(f'<text class="ink title" x="{x0 + L:.0f}" y="{y0 + 22:.0f}">{title}</text>')
        for p in range(math.ceil(ya), math.floor(yb) + 1):
            y = Y(10.0 ** p)
            body.append(f'<line class="grid" x1="{x0 + L:.0f}" x2="{x0 + pw - 8:.0f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                        f'<text class="mute" x="{x0 + L - 6:.0f}" y="{y + 4:.1f}" text-anchor="end">'
                        f'10{"".join("⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".index(c)] for c in str(p))}</text>')
        ticks = [1, 10, 100] if against_time else [16, 128, 1024, 16384]
        base = y0 + ph - B
        for t in ticks:
            if xa - 0.01 <= math.log10(t) <= xb + 0.01:
                anchor = 'end' if math.log10(t) > xb - 0.05 else 'middle'
                body.append(f'<line class="axis" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{base:.0f}" y2="{base + 4:.0f}"/>'
                            f'<text class="mute" x="{X(t):.1f}" y="{base + 18:.0f}" text-anchor="{anchor}">{t:,}{" µs" if against_time else ""}</text>')
        body.append(f'<line class="axis" x1="{x0 + L:.0f}" x2="{x0 + pw - 8:.0f}" y1="{base:.0f}" y2="{base:.0f}"/>')
        # The recommended method is drawn last, so that it is on top.
        for m in reversed(drawn):
            d = 'M' + 'L'.join(f'{X(a):.1f},{Y(b):.1f}' for a, b in lines[m])
            body.append(f'<path class="line {styles[m][1]}" d="{d}"/>')
    height = top + math.ceil(len(panels) / cols) * ph + 14
    what = 'Time for one estimate' if against_time else 'Pairs in one estimate'
    body.append(f'<text class="mute" x="{W / 2}" y="{height - 8:.0f}" text-anchor="middle">{what}. The vertical axis is the {measure}. Lower is better.</text>')
    return svg(W, height, f'{measure[0].upper() + measure[1:]} against {"time" if against_time else "the number of pairs"} for each normal method', body)


def points_chart(data):
    """The same blue noise after each method: the whole distribution, and the part near the mode."""
    W, cols, size, gap, head = 760, 3, 240, 20, 30
    body = ['<path class="dots inner" stroke-width="9" d="M8,18h0"/><text class="ink" x="20" y="22.5">Blue noise points</text>'
            '<path class="dots edge" stroke-width="9" d="M160,18h0"/><text class="ink" x="172" y="22.5">'
            'Points that began at the edge of the square or the rim of the disc</text>']
    y0 = 40
    for reach, caption in ((0.7, 'Near the mode, to 0.7σ'), (3.6, 'The whole distribution, to 3.6σ')):
        body.append(f'<text class="ink title" x="0" y="{y0 + 16}">{caption}</text>')
        y0 += 24
        for i, (m, (label, _)) in enumerate(METHODS.items()):
            x, y = (i % cols) * (size + gap), y0 + (i // cols) * (size + head)
            xy = data['points'][m]['xy']
            n = data['points'][m]['count']
            strip = 2 / math.sqrt(n * 4 / math.pi)
            dots = {'inner': [], 'edge': []}
            for a, b in zip(xy[::2], xy[1::2]):
                if max(abs(a), abs(b)) > reach:
                    continue
                if m == 'InverseCDF':
                    edge = math.erfc(max(abs(a), abs(b)) / math.sqrt(2)) < strip
                else:
                    inside = math.exp(-(a * a + b * b) / 2)          # 1 − r² of the disc point, or r² if classical
                    r2 = inside if m.endswith('Classical') or m == 'BoxMuller' else 1 - inside
                    edge = math.sqrt(r2) > 1 - strip
                dots['edge' if edge else 'inner'].append(
                    f'M{x + size / 2 + a / reach * size / 2:.1f},{y + size / 2 - b / reach * size / 2:.1f}h0')
            body.append(f'<rect fill="none" class="axis" x="{x + .5}" y="{y + .5}" width="{size - 1}" height="{size - 1}"/>')
            for css, d in dots.items():
                if d:
                    body.append(f'<path class="dots {css}" stroke-width="{5 if reach < 1 else 2.4}" d="{"".join(d)}"/>')
            body.append(f'<text class="ink" x="{x + size / 2}" y="{y + size + 18}" text-anchor="middle">{label}</text>')
        y0 += math.ceil(len(METHODS) / cols) * (size + head) + 6
    return svg(W, y0, 'The same blue noise points after each normal method', body)


def outputs():
    """{path: text} for everything that is drawn from the saved results."""
    with open(DATA, encoding='utf-8') as f:
        data = json.load(f)
    with open(PAGE, encoding='utf-8') as f:
        page = f.read()
    meta = data['meta']
    blocks = {
        'summary': summary_table(data),
        'sequences': sequence_table(data),
        'comparison': comparison_table(data),
        'blurred': blurred_table(data),
        'neither': signal_table(data, ['neither']),
        'favouring': signal_table(data, ['axis', 'centre']),
        'slope': slope_table(data),
        'spacing': spacing_table(data),
        'machine': f'Measured on {meta["date"]} with {meta["compiler"]}, on {meta["machine"]}.',
    }
    for name, text in blocks.items():
        # GitHub Pages needs the blank lines: its Markdown shows a table straight after a comment as plain text.
        page, n = re.subn(rf'(<!-- generated: {name} -->\n).*?(<!-- end -->)', lambda m: f'{m[1]}\n{text}\n\n{m[2]}', page, flags=re.S)
        assert n == 1, f'{name}: {n} places in {PAGE}'
    return {
        os.path.join(IMAGES, 'convergence-pairs.svg'): line_chart(signal_panels(data, NEITHER, False), False),
        os.path.join(IMAGES, 'convergence-favouring.svg'): line_chart(signal_panels(data, FAVOURING, False), False),
        os.path.join(IMAGES, 'convergence-time.svg'): line_chart(signal_panels(data, NEITHER, True), True),
        os.path.join(IMAGES, 'convergence-sequences.svg'): line_chart(sequence_panels(data), False, 'mean RMS error of nine signals'),
        os.path.join(IMAGES, 'convergence-points.svg'): points_chart(data),
        PAGE: page,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--build-dir', default=os.path.join(ROOT, 'build', 'convergence'), help='where to build the program')
    ap.add_argument('--sequences', nargs='+', choices=SEQUENCES, default=list(SEQUENCES), metavar='NAME',
                    help='measure only these, of ' + ', '.join(SEQUENCES))
    ap.add_argument('--draw-only', action='store_true', help='measure nothing; redraw from the saved results')
    ap.add_argument('--check', action='store_true', help='write nothing; exit 1 if a chart or table is out of date')
    args = ap.parse_args()
    if not (args.draw_only or args.check):
        measure(args.build_dir, args.sequences)
    stale = 0
    os.makedirs(IMAGES, exist_ok=True)
    for path, text in outputs().items():
        old = open(path, encoding='utf-8').read() if os.path.exists(path) else None
        if args.check and old != text:
            print(f'{os.path.relpath(path, ROOT)} is out of date: run tools/convergence/run_convergence.py --draw-only')
            stale = 1
        elif not args.check:
            with open(path, 'w', encoding='utf-8', newline='\n') as f:
                f.write(text)
    return stale


if __name__ == '__main__':
    sys.exit(main())
