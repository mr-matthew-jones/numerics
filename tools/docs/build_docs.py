#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Build docs/index.html: the reference and results page for Numerics.

The page is one self-contained HTML file in the style of the Scalable Containers docs: a sticky
header with one tab per page, light and dark themes, and tables that stack on a phone. Its
numbers come from these files, embedded in the page as JSON and drawn by its script:

    benchmarks/results/metrics.json   timings, from tools/bench/run_benchmarks.py
    docs/data/accuracy.json           accuracy sweeps, from tools/docs/run_accuracy.py
    docs/data/entropy.json            entropy of the outputs, from tools/docs/run_entropy.py

    benchmarks/results/gpu-*.json     timings and accuracy on a GPU, from tools/bench/run_gpu_benchmarks.py

The first three are for GCC. The results of another compiler are in files beside them, such as metrics-clang.json, and a switch
at the top of the page chooses between the compilers. Once there are results from a GPU, nvcc is one of them, with tables of its own.

The source of each transform is copied from include/mmj/numerics/transform/, so the
page always shows the code that was measured.

    python3 tools/docs/build_docs.py            # write docs/index.html
    python3 tools/docs/build_docs.py --check    # exit 1 if docs/index.html is out of date
"""
import argparse
import glob
import html
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
import run_benchmarks  # noqa: E402  (the compilers and their files)

METRICS = os.path.join(ROOT, 'benchmarks', 'results', 'metrics.json')
ACCURACY = os.path.join(ROOT, 'docs', 'data', 'accuracy.json')
ENTROPY = os.path.join(ROOT, 'docs', 'data', 'entropy.json')
OUT = os.path.join(ROOT, 'docs', 'index.html')
DIST_DIR = os.path.join(ROOT, 'include', 'mmj', 'numerics', 'transform')

# The compiler that the page shows at first, until the reader picks another.
DEFAULT_COMPILER = 'clang'

# Each transform class: header, what it computes, and how to use it.
CLASSES = [
    ('CosineHemisphere', 'cosine_hemisphere.hpp', 'cos θ = √(1 − u)',
     'The cosine of the polar angle for cosine-weighted directions on a hemisphere, as used for '
     'diffuse reflection. With u uniform on [0, 1), cos θ = √(1 − u). The accurate version '
     'works from the complement of the input in integers, so no precision is lost forming 1 − u.'),
    ('Exponential', 'exponential.hpp', 'x = −ln(1 − u)',
     'An exponential variate with rate 1, by inverting the distribution function. The standard '
     'version computes 1 − u in float, which loses the small values of 1 − u that give the '
     'longest tail. The accurate version forms 1 − u exactly in integers and corrects '
     'the logarithm for the rounding of 1 − u to float, so both ends keep full precision.'),
    ('Gumbel', 'gumbel.hpp', 'x = −ln(−ln u)',
     'A standard Gumbel variate, the type I extreme value distribution. The standard version rounds u to float first, which makes '
     'the upper tail coarse, and its inner logarithm loses digits near u = 1/e, where the result crosses 0. The accurate version '
     'uses a rational polynomial around that point, and 1 − u, formed in integers, in the upper tail.'),
    ('Lognormal', 'lognormal.hpp', 'x = exp(Φ⁻¹(u))',
     'A standard lognormal variate, the exponential of a standard normal one. The exponential magnifies the error of its '
     'argument, most of all in the tails. The standard version takes the normal variate of the textbook formula, which rounds u to float first. '
     'The improved version forms u exactly in integers and works in float. The accurate version keeps the normal variate in double '
     'and rounds once, at the end.'),
    ('Normal', 'normal.hpp', 'z = Φ⁻¹(u)',
     'A standard normal variate, or z-score, from one uniform sample, by a rational approximation of the inverse '
     'distribution function. The standard version is Wichura\'s PPND7 (Algorithm AS 241) as published, in float. '
     'It rounds u to float first, which loses precision near the median and in the upper tail. '
     'The improved version forms u exactly in integers and works in float, so it is always finite and has no large errors. '
     'The accurate version reads u from the integer in double and uses the symmetry of the two halves, '
     'so both tails have the same precision.'),
    ('NormalF', 'normal.hpp', 'z = Φ⁻¹(u), float u',
     'The same function for a float input u in [0, 1], for code that already has one. With the random bits, use Normal: '
     'rounding them to float loses detail near the median and in the upper tail, which no version here can recover. '
     'The standard version is Wichura\'s PPND7 as published, in float. The accurate version works in double. '
     'Both return −∞ for u = 0 and +∞ for u = 1.'),
    ('NormalPolarScaleClassical', 'normal_polar_scale.hpp', 'r′/r = √(−2 ln s / s)',
     'The radius scale factor for the Marsaglia polar method. It moves a point uniform in the unit disc from '
     'radius r to radius r′, where s = r² is the squared radius. The two coordinates of the scaled point are '
     'independent standard normal variates.'),
    ('NormalPolarScaleModified', 'normal_polar_scale.hpp', 'r′/r = √(−2 ln(1 − s) / s)',
     'The radius scale factor for a modified polar method. It moves a point from radius r to radius r′, where '
     's = r² is the squared radius. The radial mapping is reversed, so the centre of the disc maps '
     'to the centre of the normal distribution and the rim maps to infinity. This keeps the '
     'low-discrepancy or blue-noise structure of the input points over most of the '
     'distribution, particularly near the origin.'),
    ('UniformHemisphere', 'uniform_hemisphere.hpp', 'sin θ = √(1 − u²), where cos θ = u',
     'The sine of the polar angle for directions uniform on a hemisphere, where cos θ = u is '
     'uniform. The accurate version forms 1 − u² exactly in 64-bit integers.'),
    ('UniformHemisphereF', 'uniform_hemisphere.hpp', 'sin θ = √(1 − u²), where cos θ = u, float u',
     'The same function for a float input u in [0, 1]. The accurate version factors 1 − u² as '
     '(1 + u)(1 − u), which is exact near u = 1.'),
    ('UniformHemisphereComplementF', 'uniform_hemisphere.hpp', 'sin θ = √(u (2 − u)), where cos θ = 1 − u, float u',
     'The hemisphere function for a float input u in [0, 1] that is the complement of the cosine, u = 1 − cos θ. '
     'The accurate version uses the factored form u (2 − u) directly, so it never forms cos θ.'),
    ('UniformSphere', 'uniform_sphere.hpp', 'sin θ = 2√(u (1 − u)), where cos θ = 1 − 2u',
     'The sine of the polar angle for directions uniform on the whole sphere, where '
     'cos θ = 1 − 2u. The accurate version forms 1 − cos² θ exactly in 64-bit integers.'),
]
VARIANTS = ['standard', 'improved', 'accurate', 'reference']

# The classes that take a float. They are measured on x / 2^32, rounded to float, for every 32-bit x.
FLOAT_INPUT = ['NormalF', 'UniformHemisphereF', 'UniformHemisphereComplementF']

# What C++ itself provides, for the classes that have an equivalent. It is measured as the version 'language'.
LANGUAGE = {'Exponential': 'std::exponential_distribution<float>'}
# What tests/numerics/sampling/platform_accuracy.cpp compares the samplers with.
SAMPLER_TRUTH = ('a separate, more precise calculation in <code>long double</code> '
                 '(for <code>InverseCDF</code>, <code>NormalSampler</code>, <code>NormalSampler3D</code>, <code>LognormalSampler</code> and <code>GumbelSampler</code>, the <code>reference</code> of the transform)')


def read_json(path):
    if not os.path.exists(path):
        return {'meta': {}, 'metrics': {}, 'functions': {}}
    with open(path) as f:
        return json.load(f)


def function_sources():
    """{'class.variant': source} for each static function in the transform headers."""
    out = {}
    for name, header, _, _ in CLASSES:
        with open(os.path.join(DIST_DIR, header), newline='') as f:
            text = f.read().replace('\r\n', '\n').replace('MMJ_NUMERICS_HD ', '')   # only matters for CUDA
        m = re.search(r'\nclass ' + re.escape(name) + r'\n\{(.*?)\n\};', text, re.S)
        if not m:
            continue
        body = m.group(1)
        for fm in re.finditer(r'\n *(static float (\w+)\([^\n]*\})(?=\n)', body):   # on one line
            out[f'{name}.{fm.group(2)}'] = fm.group(1)
        for fm in re.finditer(r'\n( *)static float (\w+)\((?![^\n]*\}\n)(.*?)\n\1\}', body, re.S):
            indent = len(fm.group(1))
            src = 'static float ' + fm.group(2) + '(' + fm.group(3) + '\n' + ' ' * indent + '}'
            lines = [ln[indent:] if ln.startswith(' ' * indent) else ln for ln in src.split('\n')]
            out[f'{name}.{fm.group(2)}'] = '\n'.join(lines)
    return out


# The guides, docs/*.md, as GitHub Pages serves them. The addresses are absolute because this page is also read
# where the guides are not beside it: from a clone, and as results.html in the API reference.
SITE = 'https://mr-matthew-jones.github.io/numerics/'


def esc(s):
    return html.escape(s, quote=True)


def results_by_compiler():
    """The results of each compiler that has been timed, as the page's script and the text below use them."""
    out = {}
    for key in run_benchmarks.COMPILERS:
        metrics, accuracy, entropy = (read_json(run_benchmarks.results_file(p, key)) for p in (METRICS, ACCURACY, ENTROPY))
        if not metrics['metrics']:
            continue
        meta = metrics['meta']
        out[key] = {
            'label': meta['transform']['compiler'],
            'metrics': metrics['metrics'],
            'meta': meta,
            'accuracy': accuracy.get('functions', {}),
            'accuracy_meta': accuracy.get('meta', {}),
            'platforms': accuracy.get('platforms', {}),
            'samplers': accuracy.get('samplers', {}),
            'entropy': entropy.get('functions', {}),
            'flags': flags(key),
        }
    return out


def gpu_files():
    return sorted(glob.glob(os.path.join(run_benchmarks.RESULTS, 'gpu-*.json')))


# ---- page text --------------------------------------------------------------------------------

CSS = r"""
:root{color-scheme:light dark;--bg:light-dark(#fff,#16171b);--ink:light-dark(#1b1b1b,#e6e6e3);--mute:light-dark(#62656b,#9a9ca3);--line:light-dark(#d7d9de,#33363d);--box:light-dark(#f6f7f9,#1e2026);--head:light-dark(#eceef2,#262931);--link:light-dark(#0b4fb3,#7fb0ff);--acc:light-dark(#b3261e,#ff8a80);--good:light-dark(#18794e,#5fd38d);--bad:light-dark(#c62828,#ff8a80);--code:"Noto Sans Mono",ui-monospace,Menlo,Consolas,monospace}
/* One colour for each version of a function, apart from green and red, which mark only the best and the worst. The
   shades are chosen to stay distinct from each other with the common kinds of colour blindness. */
:root{--v-standard:light-dark(#64748b,#94a3b8);--v-improved:light-dark(#0b4fb3,#3f7bea);--v-accurate:light-dark(#9333ea,#cf8bff);--v-language:light-dark(#8a5a00,#f0b84a);--v-reference:var(--ink)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Noto Sans",system-ui,sans-serif;overflow-x:clip}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}a:focus-visible,button:focus-visible{outline:2px solid var(--link);outline-offset:2px}
code,pre{font-family:var(--code);font-size:.9em}code{overflow-wrap:anywhere}
pre,.scroll{overflow-x:auto}html{scroll-padding-top:72px}
h1{overflow-wrap:anywhere;font-size:clamp(28px,4.4vw,40px);line-height:1.1;margin:.2em 0 .1em;font-family:var(--code);font-weight:600}
h2{font-size:22px;margin:1.8em 0 .5em;padding-bottom:.25em;border-bottom:1px solid var(--line)}
h3{font-size:17px;margin:1.4em 0 .4em}
/* The samplers page has many short sections, so its headings stand out more, and the labels under them less. */
#samplers h2{font-size:30px;line-height:1.2;font-weight:700;margin:2em 0 .5em;border-bottom:3px solid var(--ink)}
#samplers h3{font-size:21px;margin:1.6em 0 .4em}
#samplers dl.def dt{font-weight:400;color:var(--mute)}
p,li{max-width:76ch}
table{border-collapse:collapse;width:100%;margin:.6em 0 1em}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--head);font-weight:600}
.num td:not(:first-child),.num th:not(:first-child){text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.good{color:var(--good);font-weight:600}.bad{color:var(--bad);font-weight:600}
header{position:sticky;top:0;z-index:5;background:var(--ink);color:var(--bg)}
header .in{max-width:1240px;margin:0 auto;padding:0 16px;display:flex;gap:18px;align-items:center;min-height:52px}
header b{flex:none;font-family:var(--code);font-weight:600;white-space:nowrap}
header nav{display:flex;gap:4px;overflow-x:auto}
header nav a{flex:none;color:inherit;opacity:.78;padding:14px 10px;white-space:nowrap;font-size:15px}
header nav a.on{opacity:1;box-shadow:inset 0 -3px var(--acc)}
main{max-width:1240px;margin:0 auto;padding:8px 16px 80px}
.page{display:none}.page.on{display:block}
.crumb{color:var(--mute);font-size:14px;margin-top:18px}
.note{border-left:4px solid var(--acc);padding:4px 14px;margin:1em 0;background:var(--box)}
.brief{border-left:4px solid var(--v-accurate);padding:10px 14px;margin:.8em 0 1em;background:var(--box)}
.formula{font-size:20px;margin:.9em 0 .6em}
.dir{display:block;font-size:.8em;font-weight:400;color:var(--mute)}
.meta{color:var(--mute);font-size:14px}
footer{margin-top:48px;border-top:1px solid var(--line);padding-top:12px;color:var(--mute);font-size:14px}
.ex{border:1px solid var(--line);background:var(--box);margin:.6em 0}
.ex pre{margin:0;padding:12px 14px;line-height:1.45}
.ex .lbl{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);padding:0 0 0 12px;font-size:14px;color:var(--mute)}
.ex button{font:inherit;font-size:14px;border:0;border-left:1px solid var(--line);background:none;color:var(--link);min-height:40px;padding:0 14px;cursor:pointer}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:16px;margin:1em 0}
.cards>div{border:1px solid var(--line);border-top:4px solid var(--ink);padding:4px 16px 12px}
.cards h3{font-family:var(--code)}
.ctl{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;margin:.8em 0;font-size:14px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{font:inherit;font-size:14px;border:0;border-left:1px solid var(--line);background:var(--bg);color:var(--ink);padding:6px 12px;min-height:36px;cursor:pointer}
.seg button:first-child{border-left:0}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
.sub{font-size:12px;color:var(--mute)}
.seg button:disabled{opacity:.4;cursor:default}
.bar{display:flex;align-items:center;gap:8px;justify-content:flex-end}
.bar i{display:block;height:10px;background:var(--mute);border-radius:2px;flex:none}
.bar.good i{background:var(--good)}.bar.bad i{background:var(--bad)}
tr.grp td{background:var(--head);font-weight:600;font-family:var(--code)}
td.fn{font-family:var(--code);font-size:.92em}
.chart{margin:1em 0;border:1px solid var(--line);background:var(--box);padding:8px}
.chart svg{display:block;width:100%;height:auto}
.chart text{fill:var(--ink);font:12px var(--code)}
.chart .step{stroke:var(--mute);stroke-width:1.5;fill:none;opacity:.75}.chart .step .head{fill:var(--mute);stroke:none}
.chart svg.pick [data-cls]:not(.on){opacity:.15}.chart .step.on{stroke:var(--ink);stroke-width:2;opacity:1}.chart .step.on .head{fill:var(--ink)}
.chart .ax{stroke:var(--line)}.chart .mute{fill:var(--mute)}
.tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font:13px/1.4 var(--code);padding:6px 9px;border-radius:4px;z-index:9;display:none;max-width:320px}
dl.def{display:grid;grid-template-columns:minmax(8em,max-content) minmax(0,1fr);gap:6px 18px}
dl.def dt{font-weight:600}dl.def dd{margin:0}
/* The compiler switch, and the text that depends on it: only that of the chosen compiler shows. */
.by{display:none}
/* What is only for the CPU compilers, and only for nvcc. */
[data-compiler=nvcc] .cpu,:root:not([data-compiler=nvcc]) .gpu{display:none}
#compiler{flex:none;margin-left:auto;display:flex;gap:8px;align-items:center;font-size:14px}
#compiler .seg{border-color:var(--mute)}
#compiler .seg button{background:none;color:inherit;border-color:var(--mute)}
#compiler .seg button[aria-pressed=true]{background:var(--bg);color:var(--ink)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
@media(max-width:900px){header .in{flex-wrap:wrap;gap:0 18px}header nav{order:1;width:100%}#compiler{min-height:48px}html{scroll-padding-top:112px}}
@media(max-width:600px){table{font-size:13px}th,td{padding:4px 6px}.hide-sm{display:none}}
"""

SCRIPT = r"""
const ALL = JSON.parse(document.getElementById('data').textContent);
// Everything is drawn from DATA, which holds the results of the chosen compiler: see useCompiler().
const DATA = {...ALL};
// language is what C++ itself provides. Only some classes have an equivalent, and it has no source here.
const VARIANTS = ['standard', 'improved', 'accurate', 'language', 'reference'];
const colourOf = (v) => `var(--v-${v})`;
// A column heading. language also names the standard library it was measured with, from the benchmark's record.
const heading = (v, bench, label = v) => {
  const th = el('th', {}, label), library = DATA.meta[bench]?.library;
  if (v === 'language' && library) th.append(el('div', {class: 'sub'}, library));
  return th;
};
const variantsOf = (cls) => VARIANTS.filter((v) => DATA.sources[cls + '.' + v] || (v === 'language' && DATA.language[cls]));
const tip = document.querySelector('.tip');

function ns(m) {
  if (!m) return null;
  const f = {ps: 1e-3, ns: 1, us: 1e3, 'µs': 1e3, ms: 1e6}[m.unit] ?? 1;
  return m.value * f;
}
function fmtNs(v) {
  if (v == null) return '–';
  return v < 10 ? v.toFixed(2) + ' ns' : v < 1000 ? v.toFixed(1) + ' ns' : (v / 1000).toFixed(2) + ' µs';
}
const SUP = {'-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹'};
const sup = (n) => String(n).replace(/[-0-9]/g, (c) => SUP[c]);
// Scientific notation as 1.41 × 10⁻⁸ (a power of ten alone as 10⁷).
function sci(v, digits = 2) {
  const [m, e] = v.toExponential(digits).split('e');
  const mant = m.replace(/\.?0+$/, '');
  const pow = '10' + sup(+e);
  return mant === '1' ? pow : mant === '-1' ? '−' + pow : mant.replace('-', '−') + ' × ' + pow;
}
function fmt(v, d = 3) {
  if (v == null) return '–';
  if (v === 0) return '0';
  if (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6) return sci(v);
  return v.toFixed(d);
}
const pct = (v) => v == null ? '–' : v.toFixed(2) + '%';
// Quality and entropy are rough measures, so they are shown to one decimal place.
const pct1 = (v) => v == null ? '–' : v.toFixed(1) + '%';
const bits1 = (v) => v == null ? '–' : v.toFixed(1);
const direction = (lower) => lower == null ? '' : lower ? 'lower is better' : 'higher is better';
const metric = (k) => ns(DATA.metrics[k]);
const acc = (cls, v) => DATA.accuracy[cls + '.' + v];

// The platforms: an instruction set, with or without -ffast-math. x86_64 is the default one, which has
// timings at every size and every accuracy measure. The others are timed in cache only.
const ISAS = {x86_64: 'x86-64', avx2: 'AVX2', avx512: 'AVX-512'};
const MATHS = {'': 'Default', _fast: '-ffast-math'};
// Every architecture, its extensions and their platform names. Baseline x86-64 has SSE2.
const ARCHS = {
  x86_64: {label: 'x86-64', extensions: {x86_64: 'Baseline (SSE2)', avx2: 'AVX2', avx512: 'AVX-512'}},
  arm64: {label: 'Arm', extensions: {arm64: 'Baseline (NEON)'}},
};
const platformName = (isa, math) => (ISAS[isa] ?? 'Arm') + (math ? ' with -ffast-math' : '');
const platformTime = (cls, v, p, size) => metric(`transform.${cls}.${v}.${p === 'x86_64' ? size : p}`);
const platformAcc = (cls, v, p) => p === 'x86_64' ? acc(cls, v) : DATA.platforms[p]?.[cls + '.' + v];

// Accuracy measures the comparison table can show. lower: true when smaller is better.
const MEASURES = {
  ulp_mean: {label: 'Mean ulp', get: (a) => a.ulp.mean, show: (v) => fmt(v, 4), lower: true},
  ulp_rms: {label: 'RMS ulp', get: (a) => a.ulp.rms, show: (v) => fmt(v, 4), lower: true},
  ulp_max: {label: 'Max ulp', get: (a) => a.ulp.max, show: (v) => fmt(v, 0), lower: true},
  exactness: {label: 'Exact', get: (a) => a.exactness, show: pct, lower: false},
  quality: {label: 'Quality', get: (a) => a.quality, show: pct1, lower: false},
};
const SIZES = {small: 'One thread, in cache', large: 'One thread, 4M samples', parallel: 'All threads'};

// Marks the best (green) and worst (red) of a set of [cell, value] pairs. It goes by the values as shown, so
// cells that read the same get the same colour, and a set that all reads the same gets none.
function rank(cells, lower) {
  const vals = cells.filter(([, v]) => v != null && isFinite(v)).sort(([, a], [, b]) => lower ? a - b : b - a);
  if (vals.length < 2) return;
  const best = vals[0][0].textContent, worst = vals.at(-1)[0].textContent;
  if (best === worst) return;
  for (const [c] of vals) {
    if (c.textContent === best) c.classList.add('good');
    else if (c.textContent === worst) c.classList.add('bad');
  }
}

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else if (k === 'html') e.innerHTML = v; else e.setAttribute(k, v);
  }
  for (const k of kids) e.append(k);
  return e;
}

// ---- segmented controls ----
function seg(root, name, options, value, onChange) {
  const box = el('span', {class: 'seg', role: 'group', 'aria-label': name});
  for (const [k, label] of Object.entries(options)) {
    const b = el('button', {type: 'button', 'aria-pressed': String(k === value)}, label);
    b.addEventListener('click', () => {
      for (const o of box.children) o.setAttribute('aria-pressed', String(o === b));
      onChange(k);
    });
    box.append(b);
  }
  root.append(el('span', {}, name + ' '), box);
  return box;
}

// ---- transform comparison ----
const state = {isa: 'x86_64', math: '', size: 'small', measure: 'ulp_rms'};
const timeOf = (cls, v) => platformTime(cls, v, state.isa + state.math, state.size);
const accOf = (cls, v) => platformAcc(cls, v, state.isa + state.math);

function drawComparison() {
  const tb = document.querySelector('#cmp-table tbody');
  tb.replaceChildren();
  document.querySelector('#cmp-measure').replaceChildren(
    MEASURES[state.measure].label, el('span', {class: 'dir'}, direction(MEASURES[state.measure].lower)));
  const ownT = Math.max(...DATA.classes.flatMap(([c]) => VARIANTS.map((v) => v === 'language' ? 0 : timeOf(c, v) ?? 0)));
  const allT = Math.max(...DATA.classes.flatMap(([c]) => VARIANTS.map((v) => timeOf(c, v) ?? 0)));
  const maxT = allT > 2 * ownT ? ownT : allT;  // a far slower language version gets a full bar, not all the others a tiny one
  for (const [cls] of DATA.classes) {
    tb.append(el('tr', {class: 'grp'}, el('td', {colspan: '6'}, el('a', {href: '#' + cls}, cls))));
    const timeCells = [], accCells = [];
    for (const v of VARIANTS) {
      const t = timeOf(cls, v);
      const a = accOf(cls, v);
      if (t == null && !a) continue;
      const m = MEASURES[state.measure];
      const av = a ? m.get(a) : (v === 'reference' ? null : null);
      const bad = a ? a.infinity + a.nan : null;
      const tc = el('td', {class: 'bar'}, el('i', {style: `width:${t ? Math.max(2, Math.min(90, 90 * t / maxT)) : 0}px`}), fmtNs(t));
      const ac = el('td', {}, v === 'reference' ? '(reference)' : a ? m.show(av) : '–');
      const fc = el('td', {class: 'hide-sm'}, a ? String(bad) : '–');
      if (bad) fc.classList.add('bad');
      const row = el('tr', {}, el('td', {class: 'fn'}, v), tc, ac,
                      el('td', {class: 'hide-sm'}, a ? fmt(a.ulp.max, 0) : '–'),
                      el('td', {class: 'hide-sm'}, a ? pct(a.exactness) : '–'), fc);
      tb.append(row);
      if (v !== 'reference') { timeCells.push([tc, t]); accCells.push([ac, av]); }
    }
    rank(timeCells, true);
    rank(accCells, MEASURES[state.measure].lower);
  }
  drawScatter();
}

// Connected scatter: time (x) against the chosen accuracy measure (y, log for errors), one point per
// non-reference function. An arrow joins each class's own versions in the order of STEPS. language is not a
// step towards accurate, so it stays unjoined. Narrow screens get a smaller drawing, so its text keeps its size.
const STEPS = ['standard', 'improved', 'accurate'];
const narrow = matchMedia('(max-width:600px)');
narrow.addEventListener('change', () => drawScatter());
function drawScatter() {
  const svg = document.querySelector('#scatter');
  const pts = [];
  for (const [cls] of DATA.classes) for (const v of VARIANTS) {
    const a = accOf(cls, v), t = timeOf(cls, v);
    if (a && t != null) pts.push({cls, v, t, e: Math.max(MEASURES[state.measure].get(a), 1e-4), a});
  }
  const small = narrow.matches;
  const W = small ? 380 : 760, H = small ? 440 : 420, L = small ? 56 : 64, R = 16, T = 40, B = small ? 64 : 48;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const isLog = MEASURES[state.measure].lower;
  const xs = pts.map((p) => p.t), ys = pts.map((p) => p.e);
  // A language version that is far slower than the rest goes at the right edge, with its time, so that it does not
  // squeeze the others together.
  const own = Math.max(...pts.filter((p) => p.v !== 'language').map((p) => p.t), 1);
  const x0 = 0, x1 = (Math.max(...xs) > 2 * own ? own * 1.3 : Math.max(...xs, 1)) * 1.08;
  for (const p of pts) { p.off = p.t > x1; p.x = p.off ? x1 * 0.985 : p.t; }
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (isLog) { y0 = Math.pow(10, Math.floor(Math.log10(y0))); y1 = Math.pow(10, Math.ceil(Math.log10(y1))); }
  else { y0 = Math.floor(y0 / 10) * 10; y1 = 100; }
  const X = (v) => L + (W - L - R) * (v - x0) / (x1 - x0);
  const Y = (v) => isLog ? T + (H - T - B) * (1 - (Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)))
                         : T + (H - T - B) * (1 - (v - y0) / (y1 - y0 || 1));
  let s = `<line class="ax" x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}"/><line class="ax" x1="${L}" y1="${T}" x2="${L}" y2="${H - B}"/>`;
  const step = x1 > 8 ? 2 : x1 > 4 ? 1 : 0.5;
  for (let v = 0; v <= x1; v += step) s += `<line class="ax" x1="${X(v)}" y1="${T}" x2="${X(v)}" y2="${H - B}" stroke-dasharray="2 4"/><text x="${X(v)}" y="${H - B + 16}" text-anchor="middle" class="mute">${v}</text>`;
  if (isLog) for (let v = y0; v <= y1 * 1.0001; v *= 10) s += `<line class="ax" x1="${L}" y1="${Y(v)}" x2="${W - R}" y2="${Y(v)}" stroke-dasharray="2 4"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" class="mute">${v >= 1 && v < 1e3 ? Math.round(v) : sci(v, 0)}</text>`;
  else for (let v = y0; v <= y1; v += 10) s += `<line class="ax" x1="${L}" y1="${Y(v)}" x2="${W - R}" y2="${Y(v)}" stroke-dasharray="2 4"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" class="mute">${v}%</text>`;
  const build = state.isa + state.math;
  const where = `(${platformName(state.isa, state.math)}, ${(build === 'x86_64' ? SIZES[state.size] : SIZES.small).replace(/^[A-Z](?=[a-z])/, (c) => c.toLowerCase())})`;
  const caption = small ? ['time per sample, ns', where] : ['time per sample, ns ' + where];
  caption.forEach((line, i) => {
    s += `<text x="${small ? W / 2 : (L + W - R) / 2}" y="${H - 8 - 16 * (caption.length - 1 - i)}" text-anchor="middle">${line}</text>`;
  });
  s += `<text transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${MEASURES[state.measure].label}${isLog ? ' (log)' : ''}, ${isLog ? 'lower' : 'higher'} is better</text>`;
  // The arrows go under the points. Each stops at the edge of its point, and only the last step has a head.
  const RADIUS = 6, HEAD = 9;
  for (const [cls] of DATA.classes) {
    const path = STEPS.map((v) => pts.find((p) => p.cls === cls && p.v === v)).filter(Boolean);
    let d = '', head = '';
    for (let i = 1; i < path.length; i++) {
      const [ax, ay, bx, by] = [X(path[i - 1].t), Y(path[i - 1].e), X(path[i].t), Y(path[i].e)];
      const len = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / len, uy = (by - ay) / len;
      const last = i === path.length - 1 && len > 2 * RADIUS + HEAD;
      if (len <= 2 * RADIUS) continue;  // the points touch
      const tx = bx - ux * (RADIUS + 1), ty = by - uy * (RADIUS + 1);
      const ex = last ? tx - ux * HEAD : tx, ey = last ? ty - uy * HEAD : ty;
      d += `M${ax + ux * RADIUS} ${ay + uy * RADIUS}L${ex} ${ey}`;
      if (last) head = `<path class="head" d="M${tx} ${ty}L${ex - uy * 4} ${ey + ux * 4}L${ex + uy * 4} ${ey - ux * 4}Z"/>`;
    }
    if (d) s += `<g class="step" data-cls="${cls}"><path d="${d}"/>${head}</g>`;
  }
  pts.forEach((p, i) => {
    s += `<circle data-cls="${p.cls}" data-i="${i}" cx="${X(p.x)}" cy="${Y(p.e)}" r="6" fill="${colourOf(p.v)}" stroke="var(--bg)"/>`;
    if (p.off) s += `<text data-cls="${p.cls}" x="${X(p.x) - 12}" y="${Y(p.e) + 4}" text-anchor="end">${fmtNs(p.t)} →</text>`;
  });
  VARIANTS.filter((v) => v !== 'reference').forEach((v, k) => {
    const x = small ? 14 + k * 92 : W - R - 350 + k * 90;
    s += `<circle cx="${x}" cy="16" r="5" fill="${colourOf(v)}"/><text x="${x + 10}" y="20">${v}</text>`;
  });
  svg.innerHTML = s;

  // Picking a point also picks its class: the rest of the chart fades.
  const near = (e) => {
    const box = svg.getBoundingClientRect(), k = W / box.width;
    const x = (e.clientX - box.left) * k, y = (e.clientY - box.top) * k;
    const dist = (p) => Math.hypot(X(p.x) - x, Y(p.e) - y);
    const p = pts.reduce((a, b) => (a && dist(a) <= dist(b) ? a : b), null);
    return p && dist(p) <= 20 ? p : null;
  };
  const show = (p, e) => {
    svg.classList.toggle('pick', !!p);
    svg.style.cursor = p ? 'pointer' : '';
    for (const m of svg.querySelectorAll('[data-cls]')) m.classList.toggle('on', m.dataset.cls === p?.cls);
    tip.style.display = p ? 'block' : 'none';
    if (!p) return;
    tip.innerHTML = `${p.cls}::${p.v}<br>${fmtNs(p.t)}, ${MEASURES[state.measure].label} ${MEASURES[state.measure].show(MEASURES[state.measure].get(p.a))}`;
    tip.style.left = Math.max(8, Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8)) + 'px';
    tip.style.top = (e.clientY - tip.offsetHeight - 12) + 'px';  // above, as most arrows go down
  };
  // A mouse shows a point by hovering and opens its page with a click. Touch has no hover, so the first tap on a
  // point shows it and a second tap on the same one opens its page.
  let tapped = null;
  show(null);
  svg.onpointermove = (e) => { if (e.pointerType === 'mouse') show(near(e), e); };
  svg.onpointerleave = (e) => { if (e.pointerType === 'mouse') show(null); };
  svg.onclick = (e) => {
    const p = near(e);
    if (p && (e.pointerType !== 'touch' || p === tapped)) { show(null); tapped = null; location.hash = p.cls; return; }
    tapped = p;
    show(p, e);
  };
  window.onscroll = () => { if (tapped) { tapped = null; show(null); } };
}

// ---- per-class tables ----
// How much less entropy a version's output has than the reference's.
const entropyLost = (cls, v) => {
  const a = DATA.entropy[cls + '.' + v], ref = DATA.entropy[cls + '.reference'];
  return a && ref ? ref.entropy_bits - a.entropy_bits : null;
};
// A small gap reads as such, because the rounded entropies can differ by 0.1 when the real ones hardly do.
const fmtLost = (x) => x == null ? '–' : Math.abs(x) < 0.1 ? '< 0.1' : x.toFixed(1).replace('-', '−');

function drawClass(cls) {
  const root = document.getElementById('detail-' + cls);
  if (!root) return;
  const rows = [
    ['Time, one thread, in cache', (v) => metric(`transform.${cls}.${v}.small`), fmtNs, true],
    ['Time, one thread, 4M samples', (v) => metric(`transform.${cls}.${v}.large`), fmtNs, true],
    ['Time, all threads', (v) => metric(`transform.${cls}.${v}.parallel`), fmtNs, true],
    ['Mean error, ulp', (v) => acc(cls, v)?.ulp.mean, (x) => fmt(x, 4), true],
    ['RMS error, ulp', (v) => acc(cls, v)?.ulp.rms, (x) => fmt(x, 4), true],
    ['Max error, ulp', (v) => acc(cls, v)?.ulp.max, (x) => fmt(x, 0), true],
    ['Exact (equal to the reference)', (v) => acc(cls, v)?.exactness, pct, false],
    ['Quality (resolution kept)', (v) => acc(cls, v)?.quality, pct1, false],
    ...(DATA.entropy[cls + '.reference'] ? [
      ['Output entropy, bits', (v) => DATA.entropy[cls + '.' + v]?.entropy_bits, bits1, null],
      ['Entropy lost beyond the reference, bits', (v) => entropyLost(cls, v), fmtLost, true],
      ['Distinct outputs', (v) => DATA.entropy[cls + '.' + v]?.distinct, (x) => x == null ? '–' : x.toLocaleString('en'), null],
    ] : []),
    ['Infinities', (v) => acc(cls, v)?.infinity, (x) => x == null ? '–' : String(x), true],
    ['NaNs', (v) => acc(cls, v)?.nan, (x) => x == null ? '–' : String(x), true],
    ['Mean absolute error', (v) => acc(cls, v)?.abs.mean, fmt, true],
    ['Max absolute error', (v) => acc(cls, v)?.abs.max, fmt, true],
    ['Mean relative error', (v) => acc(cls, v)?.rel.mean, fmt, true],
    ['Max relative error', (v) => acc(cls, v)?.rel.max, fmt, true],
  ];
  const vs = variantsOf(cls);
  const t = el('table', {class: 'num'});
  t.append(el('thead', {}, el('tr', {}, el('th', {}, 'Measure'), ...vs.map((v) => heading(v, 'transform')))));
  const tb = el('tbody');
  for (const [label, get, show, lower] of rows) {
    const cells = [];
    const tr = el('tr', {}, el('td', {}, label, el('span', {class: 'dir'}, direction(lower))));
    for (const v of vs) {
      const x = get(v);
      const measured = label.startsWith('Time') || label === 'Output entropy, bits' || label === 'Distinct outputs';
      const td = el('td', {}, v === 'reference' && !measured ? '' : show(x));
      tr.append(td);
      if (v !== 'reference') cells.push([td, x]);
      else td.style.color = 'var(--mute)';
    }
    const zeroBest = label === 'Infinities' || label === 'NaNs';
    if (zeroBest) for (const [td, x] of cells) { if (x) td.classList.add('bad'); }
    else if (lower !== null) rank(cells, lower);
    tb.append(tr);
  }
  t.append(tb);
  root.replaceChildren(el('div', {class: 'scroll'}, t));
}

// ---- per-class table by platform ----
function drawPlatforms(cls) {
  const root = document.getElementById('platforms-' + cls);
  if (!root) return;
  const vs = variantsOf(cls);
  const groups = [
    ['Time, one thread, in cache', (v, p) => platformTime(cls, v, p, 'small'), fmtNs, true],
    ['Mean error, ulp', (v, p) => platformAcc(cls, v, p)?.ulp.mean, (x) => fmt(x, 4), true],
    ['Max error, ulp', (v, p) => platformAcc(cls, v, p)?.ulp.max, (x) => fmt(x, 0), true],
    ['Exact (equal to the reference)', (v, p) => platformAcc(cls, v, p)?.exactness, pct, false],
    ['Quality (resolution kept)', (v, p) => platformAcc(cls, v, p)?.quality, pct1, false],
    ['Infinities and NaNs', (v, p) => { const a = platformAcc(cls, v, p); return a && a.infinity + a.nan; }, (x) => x == null ? '–' : x.toLocaleString('en'), null],
  ];
  const t = el('table', {class: 'num'});
  t.append(el('thead', {}, el('tr', {}, el('th', {}, 'Platform'), ...vs.map((v) => heading(v, 'transform')))));
  const tb = el('tbody');
  for (const [label, get, show, lower] of groups) {
    tb.append(el('tr', {class: 'grp'}, el('td', {colspan: String(vs.length + 1)}, label, el('span', {class: 'dir'}, direction(lower ?? true)))));
    for (const isa of [...Object.keys(ISAS), 'arm64']) for (const math of Object.keys(MATHS)) {
      if (vs.every((v) => platformTime(cls, v, isa + math, 'small') == null && !platformAcc(cls, v, isa + math))) continue;
      const cells = [];
      const tr = el('tr', {}, el('td', {}, platformName(isa, math)));
      for (const v of vs) {
        const x = get(v, isa + math);
        const td = el('td', {}, v === 'reference' && !label.startsWith('Time') ? '' : show(x));
        tr.append(td);
        if (v === 'reference') td.style.color = 'var(--mute)';
        else if (lower === null) { if (x) td.classList.add('bad'); }
        else cells.push([td, x]);
      }
      if (lower !== null) rank(cells, lower);
      tb.append(tr);
    }
  }
  t.append(tb);
  root.replaceChildren(el('div', {class: 'scroll'}, t));
}

// ---- resolution near the ends of [0, 1) ----

// Entropy over the first and last 2^k inputs, one row per variant. The reference row is the
// entropy of the correctly rounded outputs: what float allows there.
function endsTable(cls, vs) {
  const ks = [16, 20, 24];
  const tailKs = [...ks].reverse();   // widest windows in the middle, so the table mirrors [0, 1)
  const t = el('table', {class: 'num'});
  t.append(el('thead', {}, el('tr', {}, el('th', {}, 'Variant'),
    ...ks.map((k) => el('th', {html: `First 2<sup>${k}</sup>`})), ...tailKs.map((k) => el('th', {html: `Last 2<sup>${k}</sup>`})))));
  const tb = el('tbody');
  const cols = ks.map(() => []).concat(ks.map(() => []));
  const get = (v, end, k) => acc(cls, v)?.ends?.[end]?.find((w) => w.k === k);
  const refOf = (end, k) => { for (const v of VARIANTS) { const w = get(v, end, k); if (w) return w; } return null; };
  for (const v of [...vs.filter((v) => v !== 'reference'), 'reference']) {
    const tr = el('tr', {}, el('td', {class: 'fn'}, v));
    ['head', 'tail'].forEach((end, e) => (e ? tailKs : ks).forEach((k, i) => {
      const w = v === 'reference' ? refOf(end, k) : get(v, end, k);
      const x = w ? (v === 'reference' ? w.ref_entropy_bits : w.entropy_bits) : null;
      const td = el('td', {}, bits1(x));
      if (w && v !== 'reference') td.title = `${pct(100 * w.exact / w.count)} exact, max ${fmt(w.ulp_max, 2)} ulp`;
      if (v === 'reference') td.style.color = 'var(--mute)'; else cols[e * ks.length + i].push([td, x]);
      tr.append(td);
    }));
    tb.append(tr);
  }
  for (const c of cols) rank(c, false);
  t.append(tb);
  return t;
}

// Bits lost in each octave, with u near 0 on the left and u near 1 on the right, so the chart
// reads like the unit interval with both ends magnified.
function octaveChart(cls, vs) {
  const series = [];
  for (const v of [...vs.filter((v) => v !== 'reference'), 'reference']) {
    const src = v === 'reference' ? VARIANTS.map((w) => acc(cls, w)).find((a) => a?.octaves) : acc(cls, v);
    if (!src?.octaves) continue;
    const key = v === 'reference' ? 'ref_entropy_bits' : 'entropy_bits';
    const pts = [];
    for (const [end, list] of Object.entries(src.octaves))
      for (const o of list) if (o.j <= 24) pts.push({end, j: o.j, lost: o.domain_bits - o[key], o, v});
    series.push({v, pts});
  }
  if (!series.length) return null;
  const W = 760, H = 300, L = 52, R = 30, T = 28, B = 56, mid = (L + W - R) / 2, gap = 14;
  const maxJ = 24;
  const X = (end, j) => end === 'head' ? mid - gap - (mid - gap - L) * (j - 1) / (maxJ - 1)
                                         : mid + gap + (W - R - mid - gap) * (j - 1) / (maxJ - 1);
  const yMax = Math.max(1, Math.ceil(Math.max(...series.flatMap((s) => s.pts.map((p) => p.lost)))));
  const Y = (v) => T + (H - T - B) * (1 - v / yMax);
  let s = '';
  const step = yMax > 10 ? 2 : 1;
  for (let v = 0; v <= yMax; v += step) s += `<line class="ax" x1="${L}" y1="${Y(v)}" x2="${W - R}" y2="${Y(v)}" stroke-dasharray="2 4"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" class="mute">${v}</text>`;
  for (const end of ['head', 'tail']) for (const j of [4, 8, 12, 16, 20, 24]) {
    const lbl = end === 'head' ? `2<tspan dy="-5" font-size="9">−${j}</tspan>` : `1−2<tspan dy="-5" font-size="9">−${j}</tspan>`;
    s += `<text x="${X(end, j)}" y="${H - B + 16}" text-anchor="middle" class="mute">${lbl}</text>`;
  }
  s += `<line class="ax" x1="${mid}" y1="${T}" x2="${mid}" y2="${H - B}"/>`;
  s += `<text x="${(L + mid) / 2}" y="${H - 22}" text-anchor="middle">u near 0</text>`;
  s += `<text x="${(mid + W - R) / 2}" y="${H - 22}" text-anchor="middle">u near 1</text>`;
  s += `<text x="${mid}" y="${H - 6}" text-anchor="middle" class="mute">½ is in the middle; each step towards an edge halves the distance to that end of [0, 1)</text>`;
  s += `<text transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">bits lost in octave, lower is better</text>`;
  // The reference goes on top, thin enough to leave a version that matches it in view.
  const all = [];
  for (const {v, pts} of series) {
    for (const end of ['head', 'tail']) {
      const p = pts.filter((q) => q.end === end).sort((a, b) => a.j - b.j);
      if (p.length) s += `<polyline fill="none" stroke="${colourOf(v)}" ${v === 'reference' ? 'stroke-width="1.5" stroke-dasharray="3 6"' : 'stroke-width="2.5"'} points="${p.map((q) => `${X(end, q.j)},${Y(q.lost)}`).join(' ')}"/>`;
    }
    for (const q of pts) { all.push(q); s += `<circle data-i="${all.length - 1}" cx="${X(q.end, q.j)}" cy="${Y(q.lost)}" r="${v === 'reference' ? 1.5 : 3.5}" fill="${colourOf(v)}"/>`; }
  }
  let k = 0;
  for (const {v} of series) {
    const x = L + 10 + k * 100, y = T - 14;
    s += v === 'reference' ? `<line x1="${x - 9}" y1="${y}" x2="${x + 6}" y2="${y}" stroke="${colourOf(v)}" stroke-width="1.5" stroke-dasharray="3 3"/>`
                           : `<circle cx="${x}" cy="${y}" r="5" fill="${colourOf(v)}"/>`;
    s += `<text x="${L + 20 + k * 100}" y="${T - 10}">${v}</text>`;
    k++;
  }
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `Bits lost in each octave near both ends of the input range for ${cls}`);
  svg.innerHTML = s;
  svg.onmousemove = (e) => {
    const c = e.target.closest('circle[data-i]');
    if (!c) { tip.style.display = 'none'; return; }
    const q = all[+c.dataset.i], o = q.o;
    const where = q.end === 'head' ? `u in [2^−${q.j + 1}, 2^−${q.j})` : `1 − u in (2^−${q.j + 1}, 2^−${q.j}]`;
    const ent = q.v === 'reference' ? o.ref_entropy_bits : o.entropy_bits;
    tip.innerHTML = `${cls}::${q.v}<br>${where}<br>${o.count.toLocaleString('en')} inputs, ${bits1(ent)} of ${o.domain_bits.toFixed(0)} bits` +
      (q.v === 'reference' ? '' : `<br>${pct(100 * o.exact / o.count)} exact, max ${fmt(o.ulp_max, 2)} ulp`);
    tip.style.display = 'block'; tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px';
  };
  svg.onmouseleave = () => { tip.style.display = 'none'; };
  return el('figure', {class: 'chart'}, svg);
}

function drawEnds(cls) {
  const root = document.getElementById('ends-' + cls);
  if (!root) return;
  const vs = variantsOf(cls);
  if (!vs.some((v) => acc(cls, v)?.octaves)) { root.closest('.ends').hidden = true; return; }
  root.closest('.ends').hidden = false;
  const chart = octaveChart(cls, vs);
  root.replaceChildren(...(chart ? [chart] : []), el('div', {class: 'scroll'}, endsTable(cls, vs)));
}

// ---- round_cast and fixed_point tables ----
// A variant without a key is a heading. The rows below it are ranked separately.
function drawCast(id, prefix, variants, pairs, size) {
  const t = document.getElementById(id);
  const tb = t.tBodies[0];
  tb.replaceChildren();
  const groups = [];
  let cols;
  for (const [key, label, ranked] of variants) {
    if (!cols || !key) groups.push(cols = pairs.map(() => []));
    if (!key) {
      tb.append(el('tr', {class: 'grp'}, el('td', {colspan: String(pairs.length + 1)}, label)));
      continue;
    }
    const tr = el('tr', {}, el('td', {html: label}));
    pairs.forEach((p, i) => {
      const v = metric(`${prefix}.${key}.${p}.${size}`);
      const td = el('td', {}, fmtNs(v));
      tr.append(td);
      if (ranked) cols[i].push([td, v]);
    });
    tb.append(tr);
  }
  for (const c of groups.flat()) rank(c, true);
}
const ROUND = [['down', 'Round down', true], ['up', 'Round up', true],
  ['cast', 'Round nearest', true], ['truncate', 'Round towards zero (truncate)', true]];
const FENV = [['fenv_batch_down', 'Round down, mode set once per batch', false], ['fenv_batch_up', 'Round up, mode set once per batch', false],
  ['fenv_each_down', 'Round down, mode set around each element', false], ['fenv_each_up', 'Round up, mode set around each element', false]];
const ROUND_PAIRS = ['u32_to_f32', 'i32_to_f32', 'u64_to_f32', 'i64_to_f32', 'u64_to_f64', 'i64_to_f64'];
const LIMITED = [['down', 'Round down', true], ['limited', 'Limited', true],
  ['cast', 'Round nearest', false]];
const LIMITED_PAIRS = ['u32b24_to_f32', 'u32b31_to_f32', 'u64b31_to_f32', 'u64b32_to_f32', 'u64b31_to_f64', 'u64b53_to_f64'];
const FIXED = [['Unit', '[0, 1) → [0, 1)'], ['Full', '[0, 1) → [−1, 1)'], ['Half', '[0, 1) → [−½, ½)'],
  ['Split', '[0, ½) → [0, ½), [½, 1) → [−½, 0)']].flatMap(([range, mapping]) =>
  [[null, `${range}: ${mapping}`], ...['Down', 'Nearest', 'Truncate', 'Up'].map((d) => [`${range}.${d}`.toLowerCase(), d, true])]);
const FIXED_PAIRS = ['u32_to_f32', 'u64_to_f64'];

// The name in the measurements, the class, and what else to say about it.
const SAMPLERS = [['ExponentialSampler', 'ExponentialSampler'], ['NormalSampler', 'NormalSampler'],
  ['NormalSampler2D.Classical', 'NormalSampler2D<PolarClassical>'],
  ['NormalSampler2D.Modified', 'NormalSampler2D<PolarModified>'],
  ['NormalSampler2D.InverseCDF', 'NormalSampler2D<InverseCDF>'],
  ['NormalSampler2D.ConcentricModified', 'NormalSampler2D<ConcentricModified>'],
  ['NormalSampler2D.ConcentricClassical', 'NormalSampler2D<ConcentricClassical>'],
  ['NormalSampler2D.Covariance', 'NormalSampler2D<InverseCDF>', ', with a covariance'],
  ['NormalSampler3D', 'NormalSampler3D'], ['NormalSampler3D.Covariance', 'NormalSampler3D', ', with a covariance'],
  ['CosineHemisphereSampler', 'CosineHemisphereSampler'], ['UniformHemisphereSampler', 'UniformHemisphereSampler'],
  ['UniformSphereSampler', 'UniformSphereSampler'], ['GumbelSampler', 'GumbelSampler'], ['LognormalSampler', 'LognormalSampler'],
  ['WeibullSampler', 'WeibullSampler']];
// The API reference: on the website, or beside this page when it ships as results.html.
const API = location.pathname.endsWith('/results.html') ? '' : 'https://mr-matthew-jones.github.io/numerics/api/';
// The name of a sampler, linked to the page of its class. The methods of NormalSampler2D share one page.
const samplerLink = (key, label) => el('a', {href: `${API}classmmj_1_1numerics_1_1sampling_1_1${key.split('.')[0]}.html`}, el('code', {}, label));
// The columns of each table: the version's name in the measurements, and its heading. For the normal samplers, accurate and
// reference are the library's sampler with Real = float and Real = double. Neither is what the errors are measured against.
const SAMPLER_GROUPS = [
  {first: 'Exponential', has: (key) => key === 'ExponentialSampler', cols: [['standard', 'standard'], ['accurate', 'accurate'], ['reference', 'reference'], ['language', 'language']]},
  {first: 'Normal (Gaussian)', has: (key) => key === 'NormalSampler', cols: [['accurate', 'float'], ['reference', 'double'], ['language', 'language']]},
  {first: 'Normal (Gaussian) 2D', has: (key) => key.startsWith('NormalSampler2D'), cols: [['standard', 'standard'], ['accurate', 'float'], ['reference', 'double'], ['language', 'language']]},
  {first: 'Normal (Gaussian) 3D', has: (key) => key.startsWith('NormalSampler3D'), cols: [['accurate', 'float'], ['reference', 'double'], ['language', 'language']]},
  {first: 'Sphere', has: (key) => key.endsWith('sphereSampler') || key === 'UniformSphereSampler', cols: [['standard', 'standard'], ['accurate', 'accurate'], ['reference', 'reference']]},
  {first: 'Gumbel', has: (key) => key === 'GumbelSampler', cols: [['standard', 'standard'], ['accurate', 'accurate'], ['reference', 'reference'], ['language', 'language']]},
  {first: 'Lognormal', has: (key) => key === 'LognormalSampler', cols: [['standard', 'standard'], ['accurate', 'float'], ['reference', 'double'], ['language', 'language']]},
  {first: 'Weibull', has: (key) => key === 'WeibullSampler', cols: [['standard', 'standard'], ['accurate', 'float'], ['reference', 'double'], ['language', 'language']]}];
const SAMPLER_CONTEXT = [['generator', 'Generator alone, two values'], ['DiscSampler', `${samplerLink('DiscSampler', 'DiscSampler').outerHTML}: generator and rejection, no mapping`],
  ['std_normal_distribution', '<code>std::normal_distribution&lt;float&gt;</code>, two variates'],
  ['std_normal_distribution', '<code>std::normal_distribution&lt;float&gt;</code>, three variates', 'triple'],
  ['std_normal_distribution', '<code>std::normal_distribution&lt;float&gt;</code>, one variate', 'single'],
  ['std_exponential_distribution', '<code>std::exponential_distribution&lt;float&gt;</code>, one variate', 'single'],
  ['std_lognormal_distribution', '<code>std::lognormal_distribution&lt;float&gt;</code>, one variate', 'single'],
  ['std_weibull_distribution', '<code>std::weibull_distribution&lt;float&gt;</code>, one variate', 'single'],
  ['std_extreme_value_distribution', '<code>std::extreme_value_distribution&lt;float&gt;</code>, one variate', 'single']];
// The language versions, which have no batch form or mapping. std::normal_distribution is called twice for a pair
// and three times for a 3D point. Nothing in C++ takes a covariance.
const LANGUAGE_SAMPLERS = {NormalSampler: 'std_normal_distribution.single', NormalSampler3D: 'std_normal_distribution.triple',
  ExponentialSampler: 'std_exponential_distribution.single',
  LognormalSampler: 'std_lognormal_distribution.single', WeibullSampler: 'std_weibull_distribution.single',
  GumbelSampler: 'std_extreme_value_distribution.single'};
const samplerLanguage = (key) => LANGUAGE_SAMPLERS[key] ?? (key.startsWith('Normal') && !key.endsWith('.Covariance') ? 'std_normal_distribution.sample' : null);
const samplerTime = (key, v, step, p) => {
  const size = p === 'x86_64' ? 'small' : p;
  if (v !== 'language') return metric(`sampling.${key}.${v}.${step}.${size}`);
  return samplerLanguage(key) && step === 'sample' ? metric(`sampling.${samplerLanguage(key)}.${size}`) : null;
};

// The errors of a sampler, measured in the same way as it is timed. The names are those of the benchmarks.
const samplerAcc = (key, v, step, p) => DATA.samplers[p]?.[v !== 'language' ? `${key}.${v}.${step}`
  : samplerLanguage(key) && step === 'sample' ? samplerLanguage(key).replace(/^std_normal_distribution\..*/, 'std_normal_distribution.sample') : ''];

// A cell with a time, and below it in small text the largest error and any infinities. Returns [td, time]; rank td.firstChild.
function timeCell(t, a) {
  const td = el('td', {}, el('span', {}, fmtNs(t)));
  if (t != null && a) {
    const bad = a.infinity + a.nan;
    td.append(el('div', {class: 'sub'}, `${fmt(a.ulp.max, 0)} ulp`));
    if (bad) td.append(el('div', {class: 'sub'}, `${bad.toLocaleString('en')} infinite`));
  }
  return [td, t];
}

// The tables of the samplers on platform p, or only the one with the heading `only`. The directions have none for a batch, which they have no form for.
const samplerTables = (step, p, only) => SAMPLER_GROUPS.filter(({first}) => (!only || first === only) && !(step === 'batch' && first === 'Sphere')).map(({first, has, cols}) => {
  const tb = el('tbody');
  for (const [key, label, note = ''] of SAMPLERS.filter(([key]) => has(key))) {
    const cells = cols.map(([v]) => timeCell(samplerTime(key, v, step, p), samplerAcc(key, v, step, p)));
    rank(cells.map(([td, t]) => [td.firstChild, t]), true);
    tb.append(el('tr', {}, el('td', {}, samplerLink(key, label), note), ...cells.map(([td]) => td)));
  }
  const t = el('table', {class: 'num build'});
  t.append(el('thead', {}, el('tr', {}, el('th', {}, first), ...cols.map(([v, label]) => heading(v, p === 'x86_64' ? 'sampler' : `sampler_${p}`, label)))), tb);
  return el('div', {class: 'scroll'}, t);
});

// ---- benchmarks: one build at a time ----
const build = {arch: 'x86_64', ext: 'x86_64', math: '', step: 'sample'};

function drawBuild() {
  const p = build.ext + build.math;
  const versions = ['standard', 'accurate', 'language', 'reference'];
  const table = (first, rows, kind) => {
    const tb = el('tbody');
    for (const [label, href, get, err] of rows) {
      const cells = versions.map((v) => timeCell(get(v), err(v)));
      rank(cells.map(([td, t]) => [td.firstChild, t]), true);
      const name = el('code', {}, label);
      tb.append(el('tr', {}, el('td', {}, href ? el('a', {href}, name) : name), ...cells.map(([td]) => td)));
    }
    const t = el('table', {class: 'num build'});
    t.append(el('thead', {}, el('tr', {}, el('th', {}, first), ...versions.map((v) => heading(v, p === 'x86_64' ? kind : `${kind}_${p}`)))), tb);
    return el('div', {class: 'scroll'}, t);
  };
  const dist = DATA.classes.map(([cls]) => [cls, '#' + cls, (v) => platformTime(cls, v, p, 'small'), (v) => v === 'reference' ? null : platformAcc(cls, v, p)]);
  const measured = (rows) => rows.some(([, , get]) => versions.some((v) => get(v) != null));
  const when = (kind) => {
    const m = DATA.meta[p === 'x86_64' ? kind : `${kind}_${p}`];
    return el('p', {class: 'meta'}, m ? `Measured ${m.date} with ${m.compiler} on ${m.machine}.` : 'Not measured yet.');
  };
  document.getElementById('build-flags').textContent = DATA.flags[p];
  document.getElementById('build-smp').replaceChildren(...samplerTables(build.step, p), when('sampler'));
  document.getElementById('build-dist').replaceChildren(table('Function', dist, 'transform'), when('transform'));
  document.getElementById('build-howto').hidden = SAMPLERS.some(([key]) => versions.some((v) => samplerTime(key, v, build.step, p) != null)) && measured(dist);
}

function drawSamplers(step) {
  for (const root of document.querySelectorAll('[data-smp]')) {
    const tables = samplerTables(step, 'x86_64', root.dataset.smp);
    root.replaceChildren(...(tables.length ? tables : [el('p', {class: 'meta'}, 'These have no batched form.')]));
  }
}

// ---- set up ----
{
  const root = document.getElementById('build-ctl');
  const row = () => root.appendChild(el('div', {class: 'ctl'}));
  const [archRow, extRow, mathRow] = [row(), row(), row()];
  const drawExtensions = () => {
    extRow.replaceChildren();
    seg(extRow, 'Extensions:', ARCHS[build.arch].extensions, build.ext, (k) => { build.ext = k; drawBuild(); });
  };
  const labels = Object.fromEntries(Object.entries(ARCHS).map(([k, a]) => [k, a.label]));
  seg(archRow, 'Architecture:', labels, build.arch, (k) => {
    build.arch = k;
    build.ext = Object.keys(ARCHS[k].extensions)[0];
    drawExtensions();
    drawBuild();
  });
  drawExtensions();
  seg(mathRow, 'Options:', {'': 'None', _fast: '-ffast-math'}, build.math, (k) => { build.math = k; drawBuild(); });
  seg(document.getElementById('build-smp-ctl'), 'Time:', {sample: 'Per sample (single)', batch: 'Per sample (batched)'}, build.step, (k) => { build.step = k; drawBuild(); });
}
let sizeSeg;
// Only the default platform is timed at more than one size.
const setPlatform = (change) => {
  Object.assign(state, change);
  const other = state.isa + state.math !== 'x86_64';
  if (other) state.size = 'small';
  Object.keys(SIZES).forEach((k, i) => {
    sizeSeg.children[i].disabled = other && k !== 'small';
    sizeSeg.children[i].setAttribute('aria-pressed', String(k === state.size));
  });
  drawComparison();
};
seg(document.getElementById('cmp-ctl'), 'Instruction set:', ISAS, state.isa, (k) => setPlatform({isa: k}));
seg(document.getElementById('cmp-ctl'), 'Maths:', MATHS, state.math, (k) => setPlatform({math: k}));
sizeSeg = seg(document.getElementById('cmp-ctl'), 'Time:', SIZES, state.size, (k) => { state.size = k; drawComparison(); });
seg(document.getElementById('cmp-ctl'), 'Accuracy:', Object.fromEntries(Object.entries(MEASURES).map(([k, m]) => [k, m.label])), state.measure, (k) => { state.measure = k; drawComparison(); });
const CAST_SIZES = {small: 'In cache (4096)', large: 'From memory (4M)'};
const shown = {round: 'small', fixed: 'small', step: 'sample'};
const drawRound = () => { drawCast('rc-table', 'round_cast', ROUND, ROUND_PAIRS, shown.round); drawCast('ltd-table', 'limited', LIMITED, LIMITED_PAIRS, shown.round); drawCast('fenv-table', 'round_cast', FENV, ROUND_PAIRS, shown.round); };
const drawFixed = () => drawCast('fp-table', 'fixed_point', FIXED, FIXED_PAIRS, shown.fixed);
seg(document.getElementById('rc-ctl'), 'Size:', CAST_SIZES, shown.round, (k) => { shown.round = k; drawRound(); });
seg(document.getElementById('fp-ctl'), 'Size:', CAST_SIZES, shown.fixed, (k) => { shown.fixed = k; drawFixed(); });
seg(document.getElementById('smp-ctl'), 'Time:', {sample: 'Per sample (single)', batch: 'Per sample (batched)'}, shown.step, (k) => { shown.step = k; drawSamplers(k); });

// ---- results on a GPU ----
// These have tables of their own, because a GPU's time is that of the whole chip, over many threads.
const GPU_ROWS = {standard: 'standard', improved: 'improved', accurate: 'accurate', reference: 'reference', integer: 'integer input (candidate)',
  normcdfinvf: 'CUDA normcdfinvf', erfinvf: 'CUDA erfinvf', normcdfinv: 'CUDA normcdfinv (double)'};
let gpu = Object.keys(ALL.gpus)[0];
// Times are far below 1 ns, so they keep three digits instead of two decimals.
const fmtGpu = (v) => v == null ? '–' : Number(v.toPrecision(3)) + ' ns';

function gpuTable(first, heads, groups) {
  const tb = el('tbody');
  for (const [name, rows] of groups) {
    if (name) tb.append(el('tr', {class: 'grp'}, el('td', {colspan: String(heads.length + 1)}, el('a', {href: '#' + name}, name))));
    const columns = heads.map(() => []);
    for (const [label, ranked, values] of rows) {
      const cells = values.map((x, i) => el('td', {}, x === null ? '' : heads[i][1](x)));
      if (ranked) cells.forEach((td, i) => columns[i].push([td, values[i]]));
      tb.append(el('tr', {}, el('td', {class: 'fn'}, label), ...cells));
    }
    columns.forEach((c, i) => rank(c, heads[i][2]));
  }
  const head = el('tr', {}, el('th', {}, first), ...heads.map(([label, , lower]) => el('th', {}, label, el('span', {class: 'dir'}, direction(lower)))));
  return el('div', {class: 'scroll'}, el('table', {class: 'num'}, el('thead', {}, head), tb));
}
const GPU_TIMES = [['Time, arithmetic', fmtGpu, true], ['Time, written to memory', fmtGpu, true]];
const gpuTimes = (name) => ['arithmetic', 'memory'].map((way) => ns(ALL.gpus[gpu].metrics[`${name}.${way}`]));

function gpuTransforms(classes) {
  const heads = [...GPU_TIMES, ['Mean ulp', (v) => fmt(v, 4), true], ['Max ulp', (v) => fmt(v, 0), true], ['Exact', pct, false],
    ['Inf + NaN', (v) => v.toLocaleString('en'), true]];
  return gpuTable('Function', heads, classes.map((cls) => [classes.length > 1 ? cls : '', Object.entries(GPU_ROWS)
    .filter(([v]) => ALL.gpus[gpu].metrics[`transform.${cls}.${v}.arithmetic`])
    .map(([v, label]) => {
      const a = ALL.gpus[gpu].accuracy[`${cls}.${v}`];
      return [label, v !== 'reference', [...gpuTimes(`transform.${cls}.${v}`), ...(a ? [a.ulp.mean, a.ulp.max, a.exactness, a.infinity + a.nan] : [null, null, null, null])]];
    })]));
}

function gpuSamplers() {
  // A covariance is timed only on the CPU.
  const rows = SAMPLERS.filter(([key]) => !key.endsWith('.Covariance')).flatMap(([key, label]) => (/^(Normal|Lognormal|Weibull)/.test(key) ? [['accurate', ', float'], ['reference', ', double']] : [['accurate', '']])
    .map(([v, real]) => [samplerLink(key, real && !label.endsWith('>') ? `${label}<${real.slice(2)}>` : label.replace(/>$/, real + '>')), false, gpuTimes(`sampling.${key}.${v}.sample`)]));
  return gpuTable('Sampler', GPU_TIMES, [['', [['Generator alone', false, gpuTimes('sampling.generator.sample')], ...rows]]]);
}

function drawGpu() {
  const {meta} = ALL.gpus[gpu];
  for (const root of document.querySelectorAll('[data-gpu]')) {
    const what = root.dataset.gpu, control = el('div', {class: 'ctl'});
    seg(control, 'GPU:', Object.fromEntries(Object.entries(ALL.gpus).map(([k, g]) => [k, g.meta.gpu])), gpu, (k) => { gpu = k; drawGpu(); });
    const tables = [];
    if (what !== 'samplers') tables.push(gpuTransforms(what === 'all' ? DATA.classes.map(([c]) => c) : [what]),
      el('p', {class: 'meta'}, `Each time includes making the input, which alone takes ${fmtGpu(gpuTimes('transform.input')[0])}.`));
    if (what === 'samplers') tables.push(gpuSamplers());
    root.replaceChildren(control, el('p', {}, `Time per result of the whole GPU, ${meta.gpu}. The CPU times on this page are for one core, so the two do not compare directly.`),
      ...tables, el('p', {class: 'meta'}, `Measured ${meta.date} with ${meta.compiler} on ${meta.gpu}, ${meta.driver}.`));
  }
}

// ---- the compiler, for the whole page ----
function useCompiler(key) {
  if (key === 'nvcc') {
    useCompiler(Object.keys(ALL.compilers)[0]);   // the parts of the page that are hidden now
    document.documentElement.dataset.compiler = key;
    drawGpu();
    return;
  }
  // What is the same for every compiler is only in the first.
  Object.assign(DATA, Object.values(ALL.compilers)[0], ALL.compilers[key]);
  document.documentElement.dataset.compiler = key;
  drawBuild();
  drawComparison();
  for (const [cls] of DATA.classes) { drawClass(cls); drawPlatforms(cls); drawEnds(cls); }
  drawRound();
  drawFixed();
  drawSamplers(shown.step);
  document.getElementById('smp-context').tBodies[0].replaceChildren(...SAMPLER_CONTEXT.map(([k, label, step = 'sample']) =>
    el('tr', {}, el('td', {html: label}), el('td', {}, fmtNs(metric(`sampling.${k}.${step}.small`))))));
}
{
  // The choice is remembered for the next visit, where the browser allows it.
  const preset = document.documentElement.dataset.compiler;
  let key = preset;
  try { key = localStorage.getItem('numerics-compiler') ?? key; } catch { /* no storage */ }
  const labels = Object.fromEntries(Object.entries(ALL.compilers).map(([k, c]) => [k, c.label]));
  if (gpu) labels.nvcc = ALL.gpus[gpu].meta.compiler;
  if (!(key in labels)) key = preset;
  if (Object.keys(labels).length > 1) seg(document.getElementById('compiler'), 'Compiler:', labels, key, (k) => {
    try { localStorage.setItem('numerics-compiler', k); } catch { /* no storage */ }
    useCompiler(k);
  });
  useCompiler(key);
}

// ---- link to the API reference ----
{
  const a = document.createElement('a');
  a.href = API + 'index.html';
  a.textContent = 'API reference';
  document.getElementById('nav').append(a);
}

// ---- routing and copy buttons ----
{
  const pages = [...document.querySelectorAll('.page')];
  const links = [...document.querySelectorAll('#nav a')];
  function route() {
    const id = location.hash.slice(1) || 'overview';
    const target = document.getElementById(id);
    const page = target ? (target.classList.contains('page') ? target : target.closest('.page')) : null;
    const show = page || pages[0];
    for (const p of pages) p.classList.toggle('on', p === show);
    const navId = show.dataset.nav || show.id;
    for (const a of links) a.classList.toggle('on', a.getAttribute('href') === '#' + navId);
    if (target && target !== show) target.scrollIntoView(); else window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  route();
  document.addEventListener('click', async (e) => {
    const b = e.target.closest('button[data-copy]');
    if (!b) return;
    const code = b.closest('.ex').querySelector('pre').innerText;
    try { await navigator.clipboard.writeText(code); b.textContent = 'Copied'; }
    catch { b.textContent = 'Select and copy'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 1500);
  });
}
"""


def example(code, label='Example'):
    return (f'<div class="ex"><div class="lbl">{esc(label)}<button type="button" data-copy>Copy</button>'
            f'</div><pre><code>{esc(code)}</code></pre></div>')


# The compile options of each platform, as in cmake/platforms.cmake.
AVX2 = '-mavx2 -mfma'
AVX512 = '-mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma -mprefer-vector-width=512'


def flags(compiler):
    def fast_flags(isa):
        return '-ffast-math -fveclib=libmvec' if compiler == 'clang' and isa != 'arm64' else '-ffast-math'

    return {isa + fast: ' '.join(filter(None, ['-O3', options, fast_flags(isa) if fast else '']))
            for isa, options in (('x86_64', ''), ('avx2', AVX2), ('avx512', AVX512), ('arm64', ''))
            for fast in ('', '_fast')}


def by_compiler(results, text, tag='div'):
    """text(results) for each compiler, of which the page shows the chosen one. Written once if all are the same."""
    texts = {key: text(r) for key, r in results.items()}
    if len(set(texts.values())) == 1:
        return f'<{tag} class="cpu">{next(iter(texts.values()))}</{tag}>'
    return ''.join(f'<{tag} class="by" data-for="{key}">{t}</{tag}>' for key, t in texts.items())


def meta_line(meta, what):
    if not meta:
        return f'<p class="meta">No {what} recorded yet.</p>'
    return (f'<p class="meta">{what.capitalize()} measured {esc(meta.get("date", "?"))} with '
            f'{esc(meta.get("compiler", "?"))} on {esc(meta.get("machine", "?"))}.</p>')


def fmt_range(r):
    if not r:
        return ''
    b, e = r['begin'], r['end']
    what = {(0, 0xffffffff): 'all', (1, 0xffffffff): 'all except zero',
            (1, 0xffffff7f): 'all except those that round to 0 or 1'}[b, e]
    return f'{what} ({r["count"]:,} inputs)'


# ---- the summary at the top of each page ------------------------------------------------------
# Every figure is worked out from the recorded results, so the summaries follow them. Speeds cover every x86-64
# instruction set, in cache on one thread, and are rounded, because timings vary by several percent between runs.

BUILDS = ['x86_64', 'avx2', 'avx512']
FAST_BUILDS = [b + '_fast' for b in BUILDS]
ULP = '<a href="#method">ulp</a>'
FAST_MATH = '<code>-ffast-math</code>'


def brief(text):
    return f'<p class="brief"><strong>BRIEF:</strong> {text}</p>' if text else ''


def times(metrics, key, builds):
    """The times in ns of one benchmark on each build, or None if any is missing."""
    unit = {'ps': 1e-3, 'ns': 1, 'us': 1e3, 'ms': 1e6}
    found = [metrics.get(f'{key}.{"small" if b == "x86_64" else b}') for b in builds]
    return [m['value'] * unit[m['unit']] for m in found] if all(found) else None


def floor_to(v, step):
    return math.floor(v / step + 1e-9) * step


def ceil_to(v, step):
    return math.ceil(v / step - 1e-9) * step


def speed(ours, theirs, by='the instruction set'):
    """Compares two lists of times in words. Within 10% either way counts as equal.

    Rounds against this library: a gain is rounded down and a cost up. by is what the times in a list differ in.
    """
    ratios = [a / b for a, b in zip(ours, theirs)]
    lo, hi = min(ratios), max(ratios)
    if lo >= 0.9 and hi <= 1.1:
        return 'about as fast as'
    if lo < 0.9 and hi > 1.1:
        return (f'between {floor_to(100 / lo - 100, 5)}% faster and {ceil_to(100 * hi - 100, 5)}% slower, '
                f'depending on {by}, than')
    near, far = (1 / hi, 1 / lo) if lo < 0.9 else (lo, hi)
    to = floor_to if lo < 0.9 else ceil_to
    if far < 1.95:
        a, b = (f'{to(100 * x - 100, 5)}%' for x in (near, far))
        start = 'up to ' if near < 1.1 else 'about ' if a == b else f'{a} to '
        return f'{start}{b} {"faster" if lo < 0.9 else "slower"} than'
    start = 'up to ' if near < 1.1 else f'{to(near, 0.1):.1f} to '
    return f'{start}{to(far, 0.1):.1f} times as {"fast" if lo < 0.9 else "slow"} as'


def why_slow(ours, theirs):
    """A link to the reason, where C++'s own version is many times slower."""
    return ' (<a href="#language-version">why it is so slow</a>)' if max(b / a for a, b in zip(ours, theirs)) > 5 else ''


def fmt_ulp(v):
    return f'{v / 1e6:.3g} million' if v >= 1e6 else f'{v:,}'


def brief_entropy(name, entropy):
    """How much entropy the accurate version and its rivals lose, compared with the reference."""
    def bits(version):
        return entropy.get(f'{name}.{version}', {}).get('entropy_bits')

    best, ours, textbook = bits('reference'), bits('accurate'), bits('standard')
    if None in (best, ours, textbook):
        return ''

    # Gaps come from the unrounded entropies. More entropy than perfect rounding is scatter, not accuracy.
    def gap(v):
        d = best - v
        if abs(d) < 0.1:
            return 'within 0.1 bits'
        return f'{d:.1f} bits worse' if d > 0 else f'{-d:.1f} bits higher because its errors scatter the results'

    close = gap(ours) == 'within 0.1 bits'
    than = '' if close else ' than perfect rounding'
    own = 'within 0.1 bits of perfect rounding' if close else gap(ours) + than

    def rival(v):
        near = gap(v) == 'within 0.1 bits'
        return f'{"also " if close else ""}within 0.1 bits' if near else gap(v) + than

    language = bits('language')
    if language is None:
        rivals = f'The textbook formula is {rival(textbook)}'
    else:
        name_only = f'<code>{esc(LANGUAGE[name].split("<")[0])}</code>'
        rivals = (f'The textbook formula and {name_only} are both {rival(textbook)}'
                  if gap(language) == gap(textbook) else
                  f'The textbook formula is {rival(textbook)}, and {name_only} is {rival(language)}')
    return f'<br><a href="#method">Output entropy</a>: {ours:.1f} bits, {own}. {rivals}.'


def brief_class(name, r):
    """The accurate version of a transform class, against the textbook formula and C++'s own."""
    metrics, platforms = r['metrics'], r['platforms']

    def results(version, builds):
        found = [platforms.get(b, {}).get(f'{name}.{version}') for b in builds]
        return found if all(found) else None

    def largest(rows):
        return max(r['ulp']['max'] for r in rows)

    def bad(rows):
        return max(r['infinity'] + r['nan'] for r in rows)

    def time(version, builds):
        return times(metrics, f'transform.{name}.{version}', builds)

    ours, textbook = results('accurate', BUILDS), results('standard', BUILDS)
    fast = results('accurate', FAST_BUILDS)
    needed = [time(v, b) for v in ('accurate', 'standard') for b in (BUILDS, FAST_BUILDS)]
    swept = r['accuracy'].get(f'{name}.accurate')
    if not (ours and textbook and fast and all(needed) and swept):
        return ''
    t, t_fast, std, std_fast = needed

    inputs = {(0, 0xffffffff): 'every input', (1, 0xffffffff): 'every input except zero',
              (1, 0xffffff7f): 'every input'}[swept['begin'], swept['end']]
    if name in FLOAT_INPUT:
        inputs = f'{inputs} <a href="#float-inputs">x / 2<sup>32</sup></a>'
        if swept['end'] != 0xffffffff:
            inputs += ' that does not round to 0 or 1'
    text = f'<code>{name}</code> is within {largest(ours)} {ULP} for {inputs}. It is {speed(t, std)} the textbook formula'
    textbook_ulp = fmt_ulp(largest(textbook))
    infinite = f' and is infinite for {bad(textbook)} inputs' if bad(textbook) else ''
    language, lang = (results('language', BUILDS), time('language', BUILDS)) if name in LANGUAGE else (None, None)
    if language and lang:
        text += (f', with errors of up to {textbook_ulp} ulp{infinite}, and {speed(t, lang)} '
                 f'<code>{esc(LANGUAGE[name])}</code>{why_slow(t, lang)}, with up to {fmt_ulp(largest(language))} ulp.')
    else:
        text += f', which has errors of up to {textbook_ulp} ulp{infinite}.'
    if name == 'Normal':
        pair = brief_normal_pair(r)
        text += f' Used through <a href="#samplers"><code>NormalSampler2D</code></a>, it is {pair}.' if pair else ''

    text += brief_entropy(name, r['entropy'])
    text += f'<br><span class="meta">With {FAST_MATH}, it is within {largest(fast)} ulp and {speed(t_fast, std_fast)} the textbook formula'
    if bad(fast):
        text += f', but {bad(fast):,} inputs do not give a finite result on some instruction sets'
    return brief(text + '.</span>')


def brief_normal_pair(r):
    """The default normal sampler against std::normal_distribution. 'reference' is its Real = double."""
    metrics, samplers = r['metrics'], r['samplers']
    language = [samplers.get(b, {}).get('std_normal_distribution.sample') for b in BUILDS]
    ours = times(metrics, 'sampling.NormalSampler2D.InverseCDF.reference.sample', BUILDS)
    theirs = times(metrics, 'sampling.std_normal_distribution.sample', BUILDS)
    if not (all(language) and ours and theirs):
        return ''
    return (f'{speed(ours, theirs)} <code>std::normal_distribution&lt;float&gt;</code>{why_slow(ours, theirs)}, which has errors of up to '
            f'{fmt_ulp(max(row["ulp"]["max"] for row in language))} ulp')


# The library's version of each sampler, by default, and what C++ has in its place: its name for the times and for the errors.
DEFAULT_SAMPLERS = {
    'ExponentialSampler.accurate': ('std_exponential_distribution.single',) * 2,
    'NormalSampler.reference': ('std_normal_distribution.single', 'std_normal_distribution.sample'),
    'NormalSampler2D.InverseCDF.reference': ('std_normal_distribution.sample',) * 2,
    'NormalSampler3D.reference': ('std_normal_distribution.triple', 'std_normal_distribution.sample'),
    'CosineHemisphereSampler.accurate': None,
    'UniformHemisphereSampler.accurate': None,
    'UniformSphereSampler.accurate': None,
    'GumbelSampler.accurate': ('std_extreme_value_distribution.single',) * 2,
    'LognormalSampler.reference': ('std_lognormal_distribution.single',) * 2,
    'WeibullSampler.reference': ('std_weibull_distribution.single',) * 2,
}


def brief_samplers(r):
    """All the samplers together, against those of C++."""
    def errors(names):
        rows = [r['samplers'].get(b, {}).get(name) for name in names for b in BUILDS]
        return [row['ulp']['max'] for row in rows] if all(rows) else None

    def time(names):
        found = [times(r['metrics'], f'sampling.{name}', BUILDS) for name in names]
        return sum(found, []) if all(found) else None

    pairs = {name: language for name, language in DEFAULT_SAMPLERS.items() if language}
    ours, language = errors(f'{name}.sample' for name in DEFAULT_SAMPLERS), errors(error for _, error in pairs.values())
    t, std = time(f'{name}.sample' for name in pairs), time(name for name, _ in pairs.values())
    if None in (ours, language, t, std):
        return ''
    return brief(f'By default, every sampler is within {max(ours)} {ULP} on 2<sup>26</sup> random points. The C++ standard distributions '
                 f'have largest errors of {fmt_ulp(min(language))} to {fmt_ulp(max(language))} ulp. Where C++ has an equivalent, the library\'s sampler is '
                 f'{speed(t, std, "the sampler and the instruction set")} the C++ one{why_slow(t, std)}.')


def brief_round_cast(metrics):
    pairs = ['u32_to_f32', 'i32_to_f32', 'u64_to_f32', 'i64_to_f32', 'u64_to_f64', 'i64_to_f64']

    def time(mode):
        found = [times(metrics, f'round_cast.{mode}.{p}', ['x86_64']) for p in pairs]
        return sum(found, []) if all(found) else None

    down, up, cast = time('down'), time('up'), time('cast')
    each_down, each_up = time('fenv_each_down'), time('fenv_each_up')
    if not (down and up and cast and each_down and each_up):
        return ''
    return brief(f'<code>round_cast</code> gives the correctly rounded result in every direction. Rounding down is '
                 f'{speed(down, cast, "the types")} a plain <code>static_cast</code>, which rounds to nearest. Compared with changing '
                 f'the rounding mode around each conversion, rounding down is at least '
                 f'{math.floor(min(b / a for a, b in zip(down, each_down)))} times as fast, and rounding up at least '
                 f'{floor_to(min(b / a for a, b in zip(up, each_up)), 0.1):.1f} times.')


def brief_fixed_point(metrics):
    def time(kind):
        found = [times(metrics, f'fixed_point.{kind}.{p}', ['x86_64']) for p in ('u32_to_f32', 'u64_to_f64')]
        return sum(found, []) if all(found) else None

    down, nearest = time('unit.down'), time('unit.nearest')
    if not (down and nearest):
        return ''
    return brief(f'By default, <code>fixed_point_cast</code> rounds down to [0, 1), so it never returns 1.0. That is '
                 f'{speed(down, nearest, "the types")} rounding to nearest, which can.')


def build(gpu_results=()):
    """The page, with the results of the GPUs in these files."""
    gpus = {os.path.splitext(os.path.basename(p))[0]: read_json(p) for p in gpu_results}

    def on_gpu(text):
        return f'<div class="gpu">{text}</div>' if gpus else ''

    sources = function_sources()
    results = results_by_compiler()
    first = next(iter(results.values()))
    # Results that are the same as those of the first compiler, such as the accuracy without -ffast-math, are left out.
    # The page's script fills them in.
    data = {
        'compilers': {key: {k: v for k, v in r.items() if r is first or v != first[k]} for key, r in results.items()},
        'gpus': gpus,
        'sources': {k: True for k in sources},
        'language': LANGUAGE,
        'classes': [[c[0], c[2]] for c in CLASSES],
    }

    nav = [('overview', 'Overview'), ('conversions', 'Conversions'), ('transforms', 'Transforms'),
           ('samplers', 'Samplers'), ('benchmarks', 'Benchmarks'), ('method', 'How measured')]
    chosen = ''.join(f'[data-compiler={k}] .by[data-for={k}]{{display:contents}}' for k in results)
    out = ['<!DOCTYPE html>', f'<html lang="en" data-compiler="{DEFAULT_COMPILER if DEFAULT_COMPILER in results else next(iter(results))}">', '<head>', '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>Numerics: reference and results</title>',
           '<meta name="claude:search" content="Reference documentation for a C++ numerics library: '
           'directed-rounding integer-to-float casts, fixed-point casts and sampling functions for '
           'common distributions. Tabs per topic, tables of timings and accuracy (ulp error, '
           'exactness, infinities) with green and red highlights, and a chart of time against error.">',
           '<!-- Generated by tools/docs/build_docs.py: do not edit. -->',
           f'<style>{CSS}{chosen}</style>', '</head>', '<body>',
           '<header><div class="in"><b>Numerics</b><nav id="nav">' +
           ''.join(f'<a href="#{i}">{esc(t)}</a>' for i, t in nav) + '</nav><div id="compiler"></div></div></header>',
           '<div class="tip" role="tooltip"></div>', '<main>']

    # ---- overview ----
    out.append(f"""
<section class="page on" id="overview">
<div class="crumb">Numerics &rsaquo; mmj::numerics</div>
<h1>Numerics</h1>
<p>A header-only C++20 library for CPU and GPU (CUDA). It samples common distributions, from uniform random bits to a
finished sample, with known, tested accuracy.</p>
<p><strong>Supported platforms:</strong> x86-64 and 64-bit Arm CPUs, and NVIDIA GPUs with CUDA. The GPU code is tested on a CPU, but
has not run on a real GPU yet, and the results here are for the CPU. The <a href="https://github.com/mr-matthew-jones/numerics#supported-platforms">README</a>
lists the compilers and what is tested.</p>
<div class="cards">
<div><h3><a href="#conversions">Conversions</a></h3><p>Integers and fixed-point samples to floating point, with a chosen
rounding direction.</p></div>
<div><h3><a href="#transforms">Transforms</a></h3><p>Exponential, Gumbel, normal, lognormal, and hemisphere and sphere directions, each
as a standard, improved and accurate function, measured against a double-precision reference over every input.</p></div>
<div><h3><a href="#samplers">Samplers</a></h3><p>Efficient sampling of normal, lognormal, exponential, Weibull and Gumbel variates, and of points in the disc and on the
sphere and hemisphere, from a random or quasi-random sequence.</p></div>
</div>
<p>The library is designed to balance accuracy, speed and structure: low measured error, fast code, and mappings that
help structured inputs, such as blue noise or low-discrepancy sequences, keep their structure.</p>
<h2>Guides</h2>
<ul>
<li><a href="{SITE}conversion.html">Rounding and conversion</a>: how the casts work, and which to use.</li>
<li><a href="{SITE}transforms.html">Transforms</a>: where the textbook formulas lose precision, and how each function keeps it.</li>
<li><a href="{SITE}convergence.html">How fast normal sampling converges</a>: which sampling method leaves the least error, by number of
samples and by time.</li>
</ul>
<h2>API reference</h2>
<p>The <a href="{SITE}api/">API reference</a> documents every class and function, from the comments in the headers.</p>
<h2>Headers</h2>
<table><thead><tr><th>Header</th><th>Provides</th></tr></thead><tbody>
<tr><td><code>mmj/numerics/conversion/*.hpp</code></td><td>The <a href="#conversions">conversions</a>, in <code>mmj::numerics</code></td></tr>
<tr><td><code>mmj/numerics/transform/*.hpp</code></td><td>The <a href="#transforms">transform classes</a>, in <code>mmj::numerics::transform</code></td></tr>
<tr><td><code>mmj/numerics/sampling/*.hpp</code></td><td>The <a href="#samplers">samplers</a>, in <code>mmj::numerics::sampling</code></td></tr>
</tbody></table>
{example('''#include <cstdint>
#include <random>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
using namespace mmj::numerics;

std::uint32_t bits = 0x8000'0000;  // one stratified sample
float x = transform::Exponential::transform(bits);

std::mt19937 rng;
auto d = sampling::CosineHemisphereSampler::sample(rng);  // unit vector d.x, d.y, d.z''')}
</section>""")

    # ---- conversions ----
    out.append(f"""
<section class="page" id="conversions">
<div class="crumb">Numerics &rsaquo; Conversions</div>
<h1>Conversions</h1>
<p>Convert integers to floating point with a chosen rounding direction, and turn fixed-point random bits into
floats without bias. The transforms and samplers are built on these functions, and they are useful on their own.</p>
<p>Guide: <a href="{SITE}conversion.html">Rounding and conversion</a>.</p>
<div class="cards">
<div><h3><a href="#round-cast">round_cast</a></h3><p>Integer to float with directed rounding (down, up, nearest, towards zero), by integer
masking. Much faster than changing the floating-point environment around each conversion.</p></div>
<div><h3><a href="#fixed-point">fixed_point_cast</a></h3><p>A fixed-point integer to a float in [0, 1) or a symmetric range, with the
rounding direction chosen so the result never reaches 1.0.</p></div>
</div>
<h2>Headers</h2>
<table><thead><tr><th>Header</th><th>Provides</th></tr></thead><tbody>
<tr><td><code>mmj/numerics/conversion/round_cast.hpp</code></td><td><code>round_cast</code>, <code>round_down</code>, <code>round_up</code>, <code>round_truncate</code>, <code>round_down_limited</code>, <code>RoundDirection</code></td></tr>
<tr><td><code>mmj/numerics/conversion/fixed_point.hpp</code></td><td><code>fixed_point_cast</code>, <code>FixedRange</code></td></tr>
</tbody></table>
{example('''#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/conversion/round_cast.hpp>
using namespace mmj::numerics;

std::uint64_t n = 0x1234'5678'9abc'def1;
float lo = round_down<float>(n);   // largest float <= n
float hi = round_up<float>(n);     // smallest float >= n

std::uint32_t bits = 0xffff'ffff;
float u = fixed_point_cast<float>(bits);  // in [0, 1): rounds down, so never 1.0f''')}
</section>""")

    # ---- round_cast ----
    out.append(f"""
<section class="page" id="round-cast" data-nav="conversions">
<div class="crumb">Numerics &rsaquo; <a href="#conversions">Conversions</a> &rsaquo; round_cast</div>
<h1>round_cast</h1>
{by_compiler(results, lambda r: brief_round_cast(r['metrics']))}
<p><code>round_cast&lt;Float, RoundDirection&gt;(integer)</code> converts any integer type to <code>float</code> or
<code>double</code>, rounding down, up, to nearest or towards zero. It works on the integer bits, so it neither reads nor
changes the floating-point environment, and it is safe to call among other floating-point code.
<code>round_down</code>, <code>round_up</code> and <code>round_truncate</code> are shorthands.</p>
<h2>Performance</h2>
{on_gpu('<p>The conversions are not timed on a GPU. Choose another compiler at the top for their times on a CPU.</p>')}
<div class="cpu">
<p>Time per element; lower is better. <span class="good">Green</span> is the fastest and <span class="bad">red</span> the slowest
of the four modes in each column. Round nearest is the hardware's default mode, so it is the floor for the others.</p>
<div class="ctl" id="rc-ctl"></div>
<div class="scroll"><table class="num" id="rc-table"><thead><tr><th>Variant</th>{''.join(f'<th><code>{p.replace("_to_", " → ")}</code></th>' for p in ['u32_to_f32', 'i32_to_f32', 'u64_to_f32', 'i64_to_f32', 'u64_to_f64', 'i64_to_f64'])}</tr></thead><tbody></tbody></table></div>
<h3>When the input's range is known</h3>
<p><code>round_down_limited&lt;Float, Bits&gt;</code> gives the same result as <code>round_down</code> for unsigned inputs that the
caller knows are below 2<sup>Bits</sup>. The inputs here are below the limit in each column.</p>
<div class="scroll"><table class="num" id="ltd-table"><thead><tr><th>Variant</th>{''.join(f'<th><code>{a}</code> &lt; 2<sup>{b}</sup> → <code>{c}</code></th>' for a, b, c in [('u32', 24, 'f32'), ('u32', 31, 'f32'), ('u64', 31, 'f32'), ('u64', 32, 'f32'), ('u64', 31, 'f64'), ('u64', 53, 'f64')])}</tr></thead><tbody></tbody></table></div>
<h3>For comparison: changing the floating-point environment</h3>
<div class="note"><p>The usual alternative is to change the rounding mode with <code>fesetround</code>, convert, and restore it.
That is rarely workable in real code: the surrounding arithmetic expects round to nearest, so the mode has to be set and restored
around each conversion, which is the slow case below. Setting it once for a whole batch is fast, but only works when nothing
else runs in between. <code>round_cast</code> needs neither.</p></div>
<div class="scroll"><table class="num" id="fenv-table"><thead><tr><th>Variant</th>{''.join(f'<th><code>{p.replace("_to_", " → ")}</code></th>' for p in ['u32_to_f32', 'i32_to_f32', 'u64_to_f32', 'i64_to_f32', 'u64_to_f64', 'i64_to_f64'])}</tr></thead><tbody></tbody></table></div>
{by_compiler(results, lambda r: meta_line(r['meta'].get('round_cast'), 'timings'))}
</div>
</section>""")

    # ---- fixed_point ----
    out.append(f"""
<section class="page" id="fixed-point" data-nav="conversions">
<div class="crumb">Numerics &rsaquo; <a href="#conversions">Conversions</a> &rsaquo; fixed_point_cast</div>
<h1>fixed_point_cast</h1>
{by_compiler(results, lambda r: brief_fixed_point(r['metrics']))}
<p><code>fixed_point_cast&lt;Float, FixedRange, RoundDirection&gt;(integer)</code> reads an unsigned integer as a fixed-point
fraction. <code>FixedRange::Unit</code> maps to [0, 1), <code>Full</code> to [−1, 1), <code>Half</code> to [−½, ½) by translation, and
<code>Split</code> to [0, ½) | [−½, 0), which keeps full precision near both ends of the unit interval. The bar marks where
<code>Split</code> cuts the input, at ½: [0, ½) maps to [0, ½), and [½, 1) to [−½, 0).</p>
<p><code>RoundDirection</code> is <code>Down</code> by default. <code>Down</code> and <code>Truncate</code>, which rounds towards zero,
never return the upper end of the range. <code>Nearest</code> and <code>Up</code> can: 1.0 for <code>Unit</code> and
<code>Full</code>, and ½ for <code>Half</code> and <code>Split</code>.</p>
<h2>Performance</h2>
{on_gpu('<p>The conversions are not timed on a GPU. Choose another compiler at the top for their times on a CPU.</p>')}
<div class="cpu">
<p>Time per element; lower is better. <span class="good">Green</span> is the fastest and <span class="bad">red</span> the slowest
of the four rounding directions for each range.</p>
<div class="ctl" id="fp-ctl"></div>
<div class="scroll"><table class="num" id="fp-table"><thead><tr><th>Rounding</th><th><code>u32 → f32</code></th><th><code>u64 → f64</code></th></tr></thead><tbody></tbody></table></div>
{by_compiler(results, lambda r: meta_line(r['meta'].get('fixed_point'), 'timings'))}
</div>
</section>""")

    # ---- benchmarks, one build at a time ----
    out.append(f"""
<section class="page" id="benchmarks">
<div class="crumb">Numerics &rsaquo; Benchmarks</div>
<h1>Benchmarks</h1>
{on_gpu('<h2>Transforms</h2><div data-gpu="all"></div><h2>Samplers</h2><div data-gpu="samplers"></div>')}
<div class="cpu">
<p>Pick how the code is compiled. The tables show times for that build only, on one thread with the data in cache; lower is
better. <strong>accurate</strong> is the library's version, <strong>standard</strong> is the textbook formula in <code>float</code>, and
<strong>reference</strong> is the formula in <code>double</code>. <strong>language</strong> is what C++ itself provides, where it has
an equivalent: <code>std::normal_distribution&lt;float&gt;</code> for the normal pairs and
<code>std::exponential_distribution&lt;float&gt;</code> for <code>Exponential</code>. In each row, <span class="good">green</span> is
the fastest and <span class="bad">red</span> the slowest.</p>
<div class="note"><p>The C++ standard does not say how its distributions are computed, so <strong>language</strong> depends on the standard
library and the compiler. The column names the library. Clang uses GCC's library on Linux, and with an older one it can be more than ten
times slower: see <a href="#method">How measured</a>.</p></div>
<div id="build-ctl"></div>
<p class="meta">Compiled with <code id="build-flags"></code></p>
<div class="note" id="build-howto" hidden><p>Some of this build has not been measured yet. Timings need a real processor of that kind.
On one, with CMake, Python 3 and GCC or Clang, run these in the repository and commit the changes. To choose the compiler, add
<code>--cxx</code> to the first, such as <code>--cxx clang++</code>:</p>
{example('''python3 tools/bench/run_benchmarks.py
python3 tools/docs/build_docs.py''', 'Shell')}
</div>
<h2>Samplers</h2>
<p>Time per direction, variate or pair of variates. It includes the generator and the candidates that are rejected.
<strong>Single</strong> makes one call for each result, and <strong>batched</strong> one call for 1024 results. The directions do not have a batched form. Below each time is the largest error of any
component, over 2<sup>26</sup> random points, measured against {SAMPLER_TRUTH}. For the normal samplers, <strong>float</strong> and
<strong>double</strong> are the library's sampler with that type as <code>Real</code>. See <a href="#samplers">Samplers</a>.</p>
<div class="ctl" id="build-smp-ctl"></div>
<div id="build-smp"></div>
<h2>Transforms</h2>
<p>Time per value, for the functions of one input, with the largest error of that build over every input below each
time, and the number of inputs that give infinity, if any.
See <a href="#transforms">Transforms</a>.</p>
<div id="build-dist"></div>
</div>
</section>""")

    # ---- transform comparison ----
    out.append(f"""
<section class="page" id="transforms">
<div class="crumb">Numerics &rsaquo; mmj::numerics::transform</div>
<h1>Transforms</h1>
<p>Each class maps one 32-bit input (or one float, for the classes whose names end in <code>F</code>) to one float. Most offer a
<strong>standard</strong> version, the textbook formula in float; an <strong>accurate</strong> version that keeps
precision where the standard one loses it; and sometimes an <strong>improved</strong> version in between. Where C++ itself has an
equivalent, it is shown as <strong>language</strong>. Each is
measured against a double-precision <strong>reference</strong> over every input in its range. In ordinary code, call
<code>transform</code>, which forwards to the recommended version, currently <code>accurate</code>.</p>
<p>Guide: <a href="{SITE}transforms.html">Transforms</a>.</p>
<h2>Classes</h2>
<table><thead><tr><th>Class</th><th>Computes</th></tr></thead><tbody>
{''.join(f'<tr><td><a href="#{c[0]}"><code>{c[0]}</code></a></td><td>{esc(c[2])}</td></tr>' for c in CLASSES)}
</tbody></table>
<p>In the hemisphere and sphere classes, θ is the angle between the direction and the axis, which for a hemisphere is the
surface normal. So cos θ is the height along the axis, and sin θ is the lateral distance from it. A direction needs both.
Each class returns the one that is hard to compute accurately, because the other is simple: sin θ = √u for
<code>CosineHemisphere</code>, and the cos θ shown in the table for the rest.</p>
<h2>Results</h2>
{on_gpu('<div data-gpu="all"></div>')}
<div class="cpu">
<p>Pick a platform, a timing and an accuracy measure. A platform is an instruction set, with or without
<code>-ffast-math</code>. With it, compilers vectorise the square roots and logarithms, which is faster and less accurate, so
both change. Only x86-64 without <code>-ffast-math</code> is timed on more than one size. Within each class, <span class="good">green</span> is the best variant and
<span class="bad">red</span> the worst; the reference is not ranked. In the chart, an arrow joins the versions of each class, from standard through improved, where there
is one, to accurate. Each version has its own colour there; green and red are only for the best and worst in the tables. A point far slower than the rest is at the right edge, with its time. For the error measures, down is more accurate; left is always faster. Hover over or tap a point to pick out its class, and
click it, or tap it again, for its page.</p>
<div class="ctl" id="cmp-ctl"></div>
<figure class="chart"><svg id="scatter" viewBox="0 0 760 420" role="img" aria-label="Time against accuracy, one point per function, with an arrow from the standard to the accurate version of each class"></svg></figure>
<div class="scroll"><table class="num" id="cmp-table"><thead><tr><th>Function</th><th>Time<span class="dir">lower is better</span></th><th id="cmp-measure">RMS ulp</th><th class="hide-sm">Max ulp<span class="dir">lower is better</span></th><th class="hide-sm">Exact<span class="dir">higher is better</span></th><th class="hide-sm">Inf + NaN<span class="dir">lower is better</span></th></tr></thead><tbody></tbody></table></div>
{by_compiler(results, lambda r: meta_line(r['meta'].get('transform'), 'timings'))}
{by_compiler(results, lambda r: meta_line(r['accuracy_meta'], 'accuracy'))}
</div>
</section>""")

    # ---- one page per class ----
    for name, header, formula, text in CLASSES:
        variants = [v for v in VARIANTS if f'{name}.{v}' in sources]
        funcs = first['accuracy']   # the ranges do not depend on the compiler
        ranges = ''.join(f'<li><code>{v}</code>: {fmt_range(funcs.get(f"{name}.{v}"))}</li>'
                         for v in variants if funcs.get(f'{name}.{v}'))
        language = LANGUAGE.get(name)
        library = by_compiler(results, lambda r: esc(r['meta']['transform'].get('library', 'the standard library')), 'span')
        note = (f'<p><strong>language</strong> is <code>{esc(language)}</code>, from {library}, given the same inputs. '
                'It is measured for comparison and is not part of this library.</p>') if language else ''
        float_note = ('<p>The input is x / 2<sup>32</sup>, rounded to <code>float</code>, for every 32-bit x. Floats that this never gives, '
                      'such as those between 0 and 2<sup>−32</sup>, are not covered. See <a href="#float-inputs">How measured</a>.</p>'
                      ) if name in FLOAT_INPUT else ''
        code = ''.join(example(sources[f'{name}.{v}'], f'{name}::{v}') for v in variants)
        out.append(f"""
<section class="page" id="{name}" data-nav="transforms">
<div class="crumb">Numerics &rsaquo; <a href="#transforms">mmj::numerics::transform</a> &rsaquo; {name}</div>
<h1>{name}</h1>
{by_compiler(results, lambda r: brief_class(name, r))}
<p class="formula">{esc(formula)}</p>
<p>{esc(text)}</p>
{example(f"#include <mmj/numerics/transform/{header}>", "Header")}
<h2>Results</h2>
{on_gpu(f'<div data-gpu="{name}"></div>')}
<div class="cpu">
<p>Lower is better for time and error, higher for exactness and quality. <span class="good">Green</span> is the best of the
variants and <span class="bad">red</span> the worst; any infinity or NaN is red. The reference is in grey for comparison.</p>
{note}{float_note}<div id="detail-{name}"></div>
<h2>By platform</h2>
<p>The results above are for x86-64 without <code>-ffast-math</code>. These are for each instruction set, with and without it.</p>
<div id="platforms-{name}"></div>
{('<p>Inputs in each accuracy sweep:</p><ul>' + ranges + '</ul>') if ranges else ''}
<div class="ends">
<h2>Resolution at the ends</h2>
<p>Precision is lost at the ends of the input range, where the formula subtracts from one, so the ends are measured on
their own. The chart shows the bits lost in each octave: the inputs whose distance from the nearest end of [0, 1) is
between 2<sup>−(j+1)</sup> and 2<sup>−j</sup>, for j from 1 to 24. The dashed line is the reference, correctly rounded to float, so it
shows the loss that float precision cannot avoid. A variant on or near that line keeps all the resolution available.
The table gives the entropy, in bits, of the outputs for the first and last 2<sup>k</sup> inputs, where at most k bits
are possible. Hover a cell or a point for the exact share and the maximum error.</p>
<div id="ends-{name}"></div>
</div>
</div>
<h2>Source</h2>
{code}
</section>""")

    # ---- samplers ----
    out.append(f"""
<section class="page" id="samplers">
<div class="crumb">Numerics &rsaquo; mmj::numerics::sampling</div>
<h1>Samplers</h1>
{by_compiler(results, brief_samplers)}
<p>Each class draws 32-bit values from a random number generator, such as <code>std::mt19937</code>, or from a quasi-random sequence, and returns a
finished sample.</p>
<ul>
<li><a href="#smp-exponential">Exponential</a></li>
<li><a href="#smp-normal">Normal</a>: <a href="#smp-normal-1d">one variate</a>, <a href="#smp-normal-2d">2D points</a> and
<a href="#smp-normal-3d">3D points</a></li>
<li><a href="#smp-sphere">Sphere and hemisphere</a></li>
<li><a href="#smp-other">Others</a>: <a href="#smp-gumbel">Gumbel</a>, <a href="#smp-lognormal">lognormal</a> and <a href="#smp-weibull">Weibull</a></li>
</ul>
<p>All but the directions on the sphere and hemisphere also have:</p>
<ul>
<li><strong>Parameters,</strong> which work as in the C++ standard distributions.</li>
<li><strong>A batched form,</strong> <code>sample(out, next)</code>. It fills a whole array with the same results, in blocks that the compiler can vectorise.</li>
</ul>
<p>Guides: <a href="{SITE}sampling.html">Sampling from a random number generator</a> and
<a href="{SITE}convergence.html">How fast normal sampling converges</a>, which compares the methods for normal variates.</p>
{on_gpu('<h2>Performance</h2><div data-gpu="samplers"></div>')}
<div class="cpu">
<p>The tables show the time per result on one thread, and below it the largest error. In each row, <span class="good">green</span> is the fastest and
<span class="bad">red</span> the slowest. <strong>Single</strong> makes one call for each result, and <strong>batched</strong> one call for 1024. See
<a href="#smp-reading">Reading the tables</a> for the columns.</p>
<div class="ctl" id="smp-ctl"></div>
</div>

<h2 id="smp-exponential">Exponential</h2>
<dl class="def">
<dt>Parameters</dt><dd>The rate λ.</dd>
<dt>Draws</dt><dd>One value for each variate.</dd>
<dt>Applications</dt><dd>Free-flight distances and the times between random events.</dd>
</dl>
<div class="cpu" data-smp="Exponential"></div>

<h2 id="smp-normal">Normal</h2>
<h3 id="smp-normal-1d">One variate</h3>
<dl class="def">
<dt>Parameters</dt><dd>The mean and the standard deviation.</dd>
<dt>Draws</dt><dd>One value for each variate, which goes through the inverse CDF. So structured inputs, such as low-discrepancy sequences, keep
their structure.</dd>
<dt>Applications</dt><dd>Noise, measurement errors and random offsets.</dd>
</dl>
<div class="cpu" data-smp="Normal (Gaussian)"></div>
<h3 id="smp-normal-2d">2D points</h3>
<dl class="def">
<dt>Parameters</dt><dd>The mean, and a standard deviation, a covariance or a matrix.</dd>
<dt>Draws</dt><dd>Two values for each point with the <code>InverseCDF</code> and <code>Concentric</code> methods. The <code>Polar</code> methods need pairs of
values until one lands inside the unit disc, 1.27 pairs on average.</dd>
<dt>Methods</dt><dd><code>InverseCDF</code>, the default, is the best one for structured inputs. The <code>Polar</code> methods suit independent random
numbers.</dd>
<dt>Applications</dt><dd>Pixel filters, jitter and 2D splats.</dd>
</dl>
<div class="cpu" data-smp="Normal (Gaussian) 2D"></div>
<h3 id="smp-normal-3d">3D points</h3>
<dl class="def">
<dt>Parameters</dt><dd>The mean, and a standard deviation, a covariance or a matrix.</dd>
<dt>Draws</dt><dd>Three values for each point, one for each coordinate, by the inverse CDF.</dd>
<dt>Applications</dt><dd>Brownian motion, thermal velocities and Gaussian splats.</dd>
</dl>
<div class="cpu" data-smp="Normal (Gaussian) 3D"></div>

<h2 id="smp-sphere">Sphere and hemisphere</h2>
<dl class="def">
<dt>Parameters</dt><dd>None.</dd>
<dt>Draws</dt><dd>Pairs of values until one lands inside the unit disc, 1.27 pairs on average. <code>transform(p)</code> maps a disc point that you already
have, and <code>DiscSampler</code> makes one, with or without rejection.</dd>
<dt>Applications</dt><dd>Uniform directions, and cosine-weighted ones for diffuse reflection.</dd>
</dl>
<div class="cpu" data-smp="Sphere"></div>

<h2 id="smp-other">Others</h2>
<p>Each draws one value for each variate.</p>
<h3 id="smp-gumbel">Gumbel</h3>
<dl class="def">
<dt>Parameters</dt><dd>The location and the scale.</dd>
<dt>Applications</dt><dd>Modelling the largest of many values, and picking among weighted choices.</dd>
</dl>
<div class="cpu" data-smp="Gumbel"></div>
<h3 id="smp-lognormal">Lognormal</h3>
<dl class="def">
<dt>Parameters</dt><dd>The mean and the standard deviation of the logarithm.</dd>
<dt>Applications</dt><dd>Positive quantities that vary by a factor, such as particle sizes.</dd>
</dl>
<div class="cpu" data-smp="Lognormal"></div>
<h3 id="smp-weibull">Weibull</h3>
<dl class="def">
<dt>Parameters</dt><dd>The shape and the scale.</dd>
<dt>Applications</dt><dd>Wind speeds and times to failure.</dd>
</dl>
<div class="cpu" data-smp="Weibull"></div>

<div class="cpu">
<h2 id="smp-reading">Reading the tables</h2>
<h3>Columns</h3>
<dl class="def">
<dt>standard</dt><dd>The textbook formula in <code>float</code>.</dd>
<dt>accurate</dt><dd>The library's sampler, where it has no choice of type.</dd>
<dt>reference</dt><dd>The textbook formula in <code>double</code>, rounded once.</dd>
<dt>float, double</dt><dd>The library's sampler with that type as <code>Real</code>, as in <code>NormalSampler&lt;float&gt;</code>. The default is
<code>double</code>.</dd>
<dt>language</dt><dd>The C++ standard distribution for <code>float</code>, such as <code>std::normal_distribution&lt;float&gt;</code>, with the same
generator. It makes one value at a time, so it is called twice for a 2D point and three times for a 3D one, and has no batched form. C++ has no equivalent for
directions, or for a covariance.</dd>
</dl>
<h3>Times</h3>
<ul>
<li>They include the generator, SplitMix64, and any points that are rejected.</li>
<li>The times and errors are for the default parameters, except in the rows with a covariance and for the Weibull variates. Those have a shape of 1.5, because a shape of 1 is
the exponential distribution.</li>
<li><strong>With a covariance</strong>, the sampler multiplies each point by a triangular matrix. Without one, a branch skips that, and the times include the
branch.</li>
</ul>
<h3>Errors</h3>
<ul>
<li>Each is the largest error of any component of the result, over 2<sup>26</sup> random points. There are too many possible inputs to try them all for the
samplers that draw more than one value, so rarer points can have larger errors.</li>
<li>They are measured against {SAMPLER_TRUTH}, so no column is 0 by definition.</li>
<li><strong>The concentric methods</strong> store the disc point to 2<sup>−31</sup>, so a component very close to 0 has few correct digits. That is the
large error shown. It is the same for <code>float</code> and <code>double</code>, because both start from that stored point. Their mean error is below 1 ulp.</li>
<li><strong>The rows with a covariance</strong> show no error, because the matrix can cancel two variates to a result near 0, where a small error is
many ulp.</li>
</ul>
<h3>For comparison</h3>
<p><code>DiscSampler</code> has no mapping, so its time is the part that the directions and the <code>Polar</code> methods share.</p>
<div class="scroll"><table class="num" id="smp-context"><thead><tr><th>Function</th><th>Time</th></tr></thead><tbody></tbody></table></div>
{by_compiler(results, lambda r: meta_line(r['meta'].get('sampler'), 'timings'))}
</div>
</section>""")

    # ---- method ----
    gpu_method = '<h2>GPU</h2>\n' + ("""<p>Choosing nvcc at the top shows the results on a GPU, measured by <code>benchmarks/numerics/cuda/gpu_bench.cu</code>. A time is that of
a whole run divided by the number of results, so it is for the whole GPU. <strong>Arithmetic</strong> adds the results up on the GPU, and
<strong>written to memory</strong> stores each one there. The inputs are every 32-bit number, in an order that mixes them, because
threads run in groups of 32 that slow down when they take different branches. The accuracy is measured like that of the CPU,
for every input and against the reference computed on the CPU. The samplers are timed there but their accuracy is not measured.</p>
""" if gpus else '<p>No GPU has been measured yet.</p>\n') + """<p>To add a GPU, run <code>python3 tools/bench/run_gpu_benchmarks.py</code> on a machine that has it, and commit the files that it writes.</p>
"""

    out.append(f"""
<section class="page" id="method">
<div class="crumb">Numerics &rsaquo; How measured</div>
<h1>How measured</h1>
<h2>Accuracy</h2>
<p>The accuracy sweeps (<code>ctest -L accuracy</code>) run each function on every input in its range, up to all
2<sup>32</sup>, and compare each output with the reference function computed in double and rounded to float.
<code>tools/docs/run_accuracy.py</code> records the statistics in <code>docs/data/accuracy.json</code>.</p>
<p id="float-inputs">The classes with a <code>float</code> input, <code>NormalF</code>, <code>UniformHemisphereF</code> and
<code>UniformHemisphereComplementF</code>, get x / 2<sup>32</sup> rounded to <code>float</code>, for every 32-bit x. That is what a
sampler would pass: the inputs are uniform, and a float that several x round to counts once for each. It leaves out
the floats that never arise this way, such as those between 0 and 2<sup>−32</sup>, so the errors and times do not cover them.
<code>NormalF</code> also leaves out x = 0 and the last 128 x, which round to 0 and 1, where the result is infinite.</p>
<dl class="def">
<dt>ulp error</dt><dd>The distance from the reference in units in the last place of the reference value, in whole ulps.
Mean, RMS (root mean square) and maximum over all inputs.</dd>
<dt>Exact</dt><dd>The share of inputs whose output equals the reference exactly.</dd>
<dt>Quality</dt><dd>How much of the input's resolution survives: the entropy of the outputs as a share of the input's bits.
100% would mean that every input gives a different output.</dd>
<dt>Output entropy</dt><dd>How much of a 32-bit input the output still tells apart, in bits, with every input equally likely. It is
measured by counting how often each value occurs over all inputs. The figures come from
<code>tools/docs/run_entropy.py</code>, which also measures the reference. Even a perfect function is well below 32 bits, because many inputs round to the
same float. So the figure to compare is the entropy <strong>lost beyond the reference</strong>, whose output is the double result
rounded once to float. Errors can also scatter outputs and add entropy, so more entropy does not mean more
accuracy. Measured without <code>-ffast-math</code>.</dd>
<dt>Distinct outputs</dt><dd>The number of different values the function returns over the range, counted in the same way.</dd>
<dt>Infinities, NaNs</dt><dd>Inputs that give an infinite or NaN output. A function meant for sampling should give none.
They count as not exact, and the error statistics leave them out.</dd>
<dt>Absolute, relative error</dt><dd>|output − reference| and that divided by |reference|.</dd>
<dt>Ends</dt><dd>The entropy of the outputs for the first and last 2<sup>16</sup>, 2<sup>20</sup> and 2<sup>24</sup> inputs,
next to the entropy of the reference's outputs for the same inputs. Measured in a separate exact pass.</dd>
<dt>Octaves</dt><dd>The same entropy for each octave of distance from the nearest end: head octave j holds the inputs with
u in [2<sup>−(j+1)</sup>, 2<sup>−j</sup>), and tail octave j those with 1 − u in (2<sup>−(j+1)</sup>, 2<sup>−j</sup>].
Bits lost is the octave's input bits minus that entropy. Measured in the main sweep at no extra cost, from runs of equal neighbouring outputs,
which reads high where errors make a function waver. Entropy alone rewards
noise: a variant whose errors scatter its outputs can score above the reference, so read it with the exact share.</dd>
<dt>ulp error, ends and octaves</dt><dd>Not rounded to whole ulps, unlike the whole-range figures.</dd>
</dl>
<p>The samplers are measured on 2<sup>26</sup> random points instead (<code>sampling.platform_accuracy</code>), in each way that they are timed.
Every component is compared with the exact result, computed in <code>long double</code> and rounded to float. <code>std::normal_distribution</code>
in libstdc++ is the classical polar method, so it can be compared with the exact result for the same two inputs.</p>
<h2>Performance</h2>
<p>Timings come from Google Benchmark (<code>benchmarks/</code>; see <code>benchmarks/README.md</code>), best of 5
repetitions, as time per element. The machine is shared, which only ever adds time, so the transform timings are the best of
at least two such runs. 4M samples also wait for memory, so they vary the most. Transform inputs are stratified over the whole input range, without zero for the
normal polar classes, one per stratum, then shuffled so no variant gains from a predictable branch. <strong>In cache</strong> is 4096 samples on one thread,
<strong>4M samples</strong> is too large for any cache, and <strong>all threads</strong> splits the 4M samples across every
hardware thread and reports wall-clock time per sample. The other platforms are timed in cache only.
The samplers are timed on one thread, 1024 results at a time, with the
generator running live, so that the branch predictor cannot learn which candidates are rejected.</p>
<h2>Compilers</h2>
<p>The switch at the top of the page chooses the compiler: {' or '.join(esc(r['label']) for r in results.values())}. It changes every
timing and every accuracy figure, and the summaries that are worked out from them. Both are timed on the same machine, in turns, and use the
same standard library, GCC's, and the same maths library, glibc.</p>
<ul>
<li><strong>Without <code>-ffast-math</code></strong>, every accuracy and entropy figure is the same with both, apart from the textbook
<code>UniformSphere</code> and <code>std::normal_distribution</code> with AVX2 and AVX-512. There the compilers can combine a multiplication and an
addition into one instruction, which rounds once, and they do not always choose the same ones.</li>
<li><strong>With it</strong>, the compilers vectorise different loops, so both the times and the errors differ. Clang is also given
<code>-fveclib=libmvec</code>, or it would not use glibc's vector logarithm.</li>
<li><strong>On x86-64 without AVX2</strong>, some of Clang 18's <code>reference</code> functions are very slow with <code>-ffast-math</code>, because it
calls glibc's AVX2 logarithm from code that uses only SSE.</li>
</ul>
<h2>Platforms</h2>
<p>x86-64, AVX2 and AVX-512 are each measured with and without <code>-ffast-math</code>, for speed and accuracy, from loops that
the compiler can vectorise. GCC needs <code>-ffast-math</code> to vectorise the logarithm, and the vector logarithm is less accurate than the
scalar one. The compiler may also replace square roots and divisions with estimates that it then refines. The errors depend on
the compiler and the maths library, so another compiler can give different ones. The reference is always built
without <code>-ffast-math</code>.</p>
<p>The flag was given to the compiler but not to the linker. When GCC links a program with <code>-ffast-math</code>, the
program may also treat subnormal numbers as zero, which these results do not include.</p>
{gpu_method}<h2 id="language-version">The language version</h2>
<p><code>std::exponential_distribution&lt;float&gt;</code> takes a generator instead of a number, so it is given one that returns the
chosen 32-bit input. That lets it be timed and swept over every input like the other versions.
<code>std::normal_distribution&lt;float&gt;</code> draws a varying number of inputs, so its error is measured on random points, like the
samplers.</p>
<p>The results depend on the standard library, so the column names the one it was measured with. Clang uses GCC's library on Linux.
These times are for plain x86-64, on an Intel Xeon at 2.10 GHz on 28 Dec 2026:</p>
<div class="scroll"><table class="num"><thead><tr><th>Compiler</th><th>Standard library</th><th>Exponential, in a loop</th><th>Exponential, one call</th><th>Normal, two values</th></tr></thead><tbody>
<tr><td>GCC 13.3</td><td>GCC 13</td><td>3.6 ns</td><td>4.2 ns</td><td>16 ns</td></tr>
<tr><td>GCC 16.2</td><td>GCC 16</td><td>3.7 ns</td><td>4.3 ns</td><td>13 ns</td></tr>
<tr><td>Clang 18.1</td><td>GCC 13</td><td>60 ns</td><td>65 ns</td><td>170 ns</td></tr>
<tr><td>Clang 23.1</td><td>GCC 13</td><td>4.9 ns</td><td>61 ns</td><td>17 ns</td></tr>
<tr><td>Clang 23.1</td><td>GCC 16</td><td>3.9 ns</td><td>4.0 ns</td><td>15 ns</td></tr>
</tbody></table></div>
<p>In a loop, the compiler can see the whole loop around the draw, as in the other tables. For one call, the draw is in a function that is
not inlined.</p>
<p>The slow times are not from the logarithm of the random value. On every draw, <code>std::generate_canonical</code> in GCC 13's
library also works out how many random bits the generator gives per call, as log(max − min + 1) / log(2) in <code>long double</code>.
Both logarithms are of constants, the same for every draw. GCC evaluates them once, when it compiles. Clang 18 computes them
again on each draw. Clang 23 does too, unless it can move them out of a loop. GCC 16's library has no such logarithms.</p>
<p>The accuracy is the same with both libraries: the formula of <code>Exponential::standard</code>, with the input rounded to nearest
instead of down. They differ only for the last 128 inputs, which round to 1. GCC 13's library uses the float below 1 instead, and GCC 16's
discards them and draws again.</p>
<h2>Rebuilding this page</h2>
{example('''cmake --preset release && cmake --build --preset release
python3 tools/docs/run_accuracy.py --build-dir build/release   # accuracy sweeps, tens of minutes
python3 tools/docs/run_entropy.py                              # output entropy, a few minutes and 4 GB
python3 tools/bench/run_benchmarks.py                          # timings
python3 tools/docs/build_docs.py                               # writes docs/index.html''', 'Shell')}
</section>""")

    payload = json.dumps(data, separators=(',', ':'), ensure_ascii=False).replace('</', '<\\/')
    out += ['<footer>Copyright © 2025–2027 Matthew Jones</footer>', '</main>', f'<script type="application/json" id="data">{payload}</script>',
            f'<script>{SCRIPT}</script>', '</body>', '</html>', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--check', action='store_true', help='exit 1 if docs/index.html is out of date')
    args = ap.parse_args()
    page = build(gpu_files())
    if args.check:
        current = open(OUT).read() if os.path.exists(OUT) else ''
        if current != page:
            print(f'{os.path.relpath(OUT, ROOT)} is out of date: run tools/docs/build_docs.py')
            return 1
        return 0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        f.write(page)
    print(f'> {os.path.relpath(OUT, ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
