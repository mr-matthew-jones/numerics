# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2025-2026 Matthew Jones
"""Run the benchmarks, save the results as named metrics, and write the results tables.

    python3 tools/bench/run_benchmarks.py                    # build in build/bench, run all
    python3 tools/bench/run_benchmarks.py --benchmark_filter='\\.small$'   # rerun some
    python3 tools/bench/run_benchmarks.py --cxx clang++      # with another compiler, in build/bench-clang++
    python3 tools/bench/run_benchmarks.py --tables-only      # rewrite the tables from metrics.json

or, from a CMake build configured with -DMMJ_NUMERICS_BUILD_BENCHMARKS=ON,
cmake --build <dir> --target mmj_numerics_benchmarks.

On 64-bit Arm it runs only the arm64 platforms, and keeps every x86-64 result.

The benchmarks are Google Benchmark programs (benchmarks/gbench.hpp gives the conventions); each
writes JSON with --benchmark_out, which gbench_json.py turns into named metrics. Arguments that
start with --benchmark_ are passed to every benchmark program run, so a --benchmark_filter run
replaces only the metrics it measured.

Writes benchmarks/results/metrics.json (every metric, with a note of where and when it was
measured) and the same numbers as tables, in RESULTS.md.
Each compiler other than GCC has its own files, such as metrics-clang.json and RESULTS-clang.md, so a run replaces only
the results of the compiler it used. Benchmarks that are not rerun keep their earlier results.
"""
import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import gbench_json  # noqa: E402

RESULTS = os.path.join(ROOT, 'benchmarks', 'results')
METRICS = os.path.join(RESULTS, 'metrics.json')
TABLES = os.path.join(RESULTS, 'RESULTS.md')

# The compilers that results are kept for, and what the tables and the results page call them. The
# results of the first are in the files with the plain names.
COMPILERS = {'gcc': 'GCC', 'clang': 'Clang', 'msvc': 'MSVC'}

# The platforms in cmake/platforms.cmake that are timed separately, and what the tables call them. The
# 'transform' benchmark itself is the platform x86_64.
PLATFORMS = {
    'x86_64_fast': 'x86-64 with `-ffast-math`',
    'avx2': 'AVX2',
    'avx2_fast': 'AVX2 with `-ffast-math`',
    'avx512': 'AVX-512',
    'avx512_fast': 'AVX-512 with `-ffast-math`',
    'arm64': 'Arm (NEON)',
    'arm64_fast': 'Arm (NEON) with `-ffast-math`',
}
ARM = platform.machine().lower() in ('aarch64', 'arm64')


def _platform_metrics(kind, name):
    return lambda i: i.startswith(kind + '.') and i.endswith('.' + name)


# Each benchmark, the executable it runs, and the metric names it owns (replaced on a rerun). Where two share an
# executable, the regular expression selects the part to run.
BENCHES = {
    'round_cast': ('round_cast_bench', lambda i: i.startswith(('round_cast.', 'limited.')), r'^(round_cast|limited)\.'),
    'fixed_point': ('round_cast_bench', lambda i: i.startswith('fixed_point.'), r'^fixed_point\.'),
    'transform': ('transform_bench',
                     lambda i: i.startswith('transform.') and i.rsplit('.', 1)[1] not in PLATFORMS),
    **{f'transform_{p}': (f'transform_bench_{p}', _platform_metrics('transform', p)) for p in PLATFORMS},
    'sampler': ('sampler_bench', lambda i: i.startswith('sampling.') and i.rsplit('.', 1)[1] not in PLATFORMS),
    **{f'sampler_{p}': (f'sampler_bench_{p}', _platform_metrics('sampling', p)) for p in PLATFORMS},
}
# The benchmarks for this processor's architecture. The ones without a platform in their name are x86-64 results.
DEFAULT = [b for b in BENCHES if ARM == ('_arm64' in b)]
UNSUPPORTED = 77  # what a benchmark for a platform returns on a processor without it


def sh(cmd, **kw):
    print('+', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def machine():
    cpu = platform.processor() or platform.machine()
    try:
        with open('/proc/cpuinfo') as f:
            m = re.search(r'^model name\s*:\s*(.+)$', f.read(), re.M)
            if m:
                cpu = re.sub(r'\s+', ' ', m.group(1)).replace('(R)', '').replace('(TM)', '')
    except OSError:
        pass
    if ARM:  # /proc/cpuinfo has no model name there, and macOS has no /proc
        for cmd, pattern in ((['sysctl', '-n', 'machdep.cpu.brand_string'], r'^(.+)$'),
                             (['lscpu'], r'^Model name:\s*(.+)$')):
            try:
                m = re.search(pattern, subprocess.run(cmd, capture_output=True, text=True).stdout, re.M)
            except OSError:
                continue
            if m:
                cpu = m.group(1)
                break
    return f'{os.cpu_count()} logical CPUs, {cpu.strip()}'


def compiler_key(name):
    """The key in COMPILERS of what compiler() calls a compiler, such as "GCC 13.3" or "Apple Clang 17.0"."""
    for key, label in COMPILERS.items():
        if label in name:
            return key
    sys.exit(f'cannot tell which compiler "{name}" is, so there is nowhere to record its results')


def results_file(path, key):
    """The file for a compiler's results: metrics.json is metrics-clang.json for Clang."""
    stem, ext = os.path.splitext(path)
    return path if key == next(iter(COMPILERS)) else f'{stem}-{key}{ext}'


def compiler_path(build_dir):
    cache = os.path.join(build_dir, 'CMakeCache.txt')
    for up in ('..', os.path.join('..', '..')):
        if not os.path.exists(cache):
            cache = os.path.join(build_dir, up, 'CMakeCache.txt')
    cxx = 'c++'
    if os.path.exists(cache):
        with open(cache) as f:
            m = re.search(r'^CMAKE_CXX_COMPILER:\w+=(.+)$', f.read(), re.M)
            if m:
                cxx = m.group(1)
    return cxx


def compiler(build_dir):
    cxx = compiler_path(build_dir)
    try:
        text = subprocess.run([cxx, '--version'], capture_output=True, text=True).stdout
    except OSError:
        return os.path.basename(cxx)
    first = (text.splitlines() or [''])[0]
    m = re.search(r'version (\d+\.\d+)', first)
    if 'clang' in first.lower() and m:
        return ('Apple Clang ' if 'Apple' in first else 'Clang ') + m.group(1)
    m = re.search(r'(\d+\.\d+)\.\d+\s*$', first)
    if 'Free Software Foundation' in text and m:
        return 'GCC ' + m.group(1)
    m = re.search(r'Version (\d+\.\d+)', text)
    if 'Microsoft' in text and m:
        return 'MSVC ' + m.group(1)
    return first.strip() or os.path.basename(cxx)


def standard_library(build_dir):
    """The C++ standard library that the compiler uses, such as "GCC 13 library", or None if it cannot be told."""
    try:
        text = subprocess.run([compiler_path(build_dir), '-std=c++20', '-dM', '-E', '-x', 'c++', '-'],
                              input='#include <version>', capture_output=True, text=True).stdout
    except OSError:
        return None
    for macro, name, scale in (('_GLIBCXX_RELEASE', 'GCC', 1), ('_LIBCPP_VERSION', 'LLVM', 10000)):
        m = re.search(rf'^#define {macro} (\d+)', text, re.M)
        if m:
            return f'{name} {int(m.group(1)) // scale} library'
    return None


def configure_and_build(build_dir, cxx=None):
    sh(['cmake', '-S', ROOT, '-B', build_dir, '-DCMAKE_BUILD_TYPE=Release',
        '-DMMJ_NUMERICS_BUILD_BENCHMARKS=ON', '-DMMJ_NUMERICS_BUILD_TESTS=OFF',
        *([f'-DCMAKE_CXX_COMPILER={cxx}'] if cxx else [])])
    sh(['cmake', '--build', build_dir, '-j', str(os.cpu_count() or 2)])


def run_gbench(exe, bench_args):
    """Run a Google Benchmark program; return its metric records, or None if this processor cannot run it."""
    with tempfile.NamedTemporaryFile('r', suffix='.json', delete=False) as f:
        path = f.name
    try:
        try:
            sh([exe, f'--benchmark_out={path}', '--benchmark_out_format=json', *bench_args])
        except subprocess.CalledProcessError as e:
            if e.returncode == UNSUPPORTED:
                return None
            raise
        return gbench_json.records(gbench_json.load(path))
    finally:
        os.unlink(path)


# ---- RESULTS.md ------------------------------------------------------------------------------

ROUND_VARIANTS = [
    ('cast', 'Round nearest (`static_cast`)'),
    ('down', '`round_down`'),
    ('up', '`round_up`'),
    ('truncate', '`round_truncate`'),
    ('fenv_batch_down', '`fesetround` once per batch, down'),
    ('fenv_batch_up', '`fesetround` once per batch, up'),
    ('fenv_each_down', '`fesetround` per element, down'),
    ('fenv_each_up', '`fesetround` per element, up'),
]
ROUND_PAIRS = ['u32_to_f32', 'i32_to_f32', 'u64_to_f32', 'i64_to_f32', 'u64_to_f64', 'i64_to_f64']
LIMITED_VARIANTS = [
    ('cast', 'Round nearest (`static_cast`)'),
    ('down', '`round_down`'),
    ('limited', '`round_down_limited`'),
]
LIMITED_PAIRS = ['u32b24_to_f32', 'u32b31_to_f32', 'u64b31_to_f32', 'u64b32_to_f32',
                 'u64b31_to_f64', 'u64b53_to_f64']
FIXED_VARIANTS = [
    ('multiply.nearest', '`static_cast` × 2<sup>-N</sup> (can give 1.0)'),
    *((f'{r}.{d}'.lower(), f'`fixed_point_cast`, {r}, {d}')
      for r in ('Unit', 'Full', 'Half', 'Split') for d in ('Down', 'Nearest', 'Truncate', 'Up')),
]
FIXED_PAIRS = ['u32_to_f32', 'u64_to_f64']
SIZES = [('small', '4096 elements, in cache'), ('large', '4M elements, from memory')]
# Each class and the inputs it is measured on, as add_class() in transform_bench.cpp sets them.
DIST_CLASSES = [
    ('CosineHemisphere', 'all'),
    ('Exponential', 'all'),
    ('Gumbel', 'all'),
    ('Lognormal', 'all'),
    ('Normal', 'all'),
    ('NormalF', 'all, rounded to `float`, except 0 and 1'),
    ('NormalPolarScaleClassical', 'all except zero'),
    ('NormalPolarScaleModified', 'all except zero'),
    ('UniformHemisphere', 'all'),
    ('UniformHemisphereF', 'all, rounded to `float`'),
    ('UniformHemisphereComplementF', 'all, rounded to `float`'),
    ('UniformSphere', 'all'),
]
DIST_VARIANTS = ['standard', 'improved', 'accurate', 'language', 'reference']
DIST_SIZES = [('small', 'one thread, 4096 elements, in cache'),
              ('large', 'one thread, 4M elements'),
              ('parallel', '4M elements on every hardware thread, wall-clock'),
              *((p, f'{label}: one thread, 4096 elements, in cache') for p, label in PLATFORMS.items())]

SAMPLERS = [
    ('CosineHemisphereSampler', '`CosineHemisphereSampler`'),
    ('UniformHemisphereSampler', '`UniformHemisphereSampler`'),
    ('UniformSphereSampler', '`UniformSphereSampler`'),
    ('NormalSampler2D.Classical', '`NormalSampler2D<PolarClassical>`'),
    ('NormalSampler2D.Modified', '`NormalSampler2D<PolarModified>`'),
    ('NormalSampler2D.InverseCDF', '`NormalSampler2D<InverseCDF>`'),
    ('NormalSampler2D.ConcentricModified', '`NormalSampler2D<ConcentricModified>`'),
    ('NormalSampler2D.ConcentricClassical', '`NormalSampler2D<ConcentricClassical>`'),
    ('NormalSampler2D.Covariance', '`NormalSampler2D<InverseCDF>`, with a covariance'),
]
NORMAL_SAMPLER = [('NormalSampler', '`NormalSampler`')]
NORMAL_SAMPLER_3D = [('NormalSampler3D', '`NormalSampler3D`'), ('NormalSampler3D.Covariance', '`NormalSampler3D`, with a covariance')]
EXPONENTIAL_SAMPLER = [('ExponentialSampler', '`ExponentialSampler`')]
GUMBEL_SAMPLER = [('GumbelSampler', '`GumbelSampler`')]
LOGNORMAL_SAMPLER = [('LognormalSampler', '`LognormalSampler`')]
WEIBULL_SAMPLER = [('WeibullSampler', '`WeibullSampler`, shape 1.5')]
# The tables, each with the columns' names in the metrics and their headings. For the normal variates and points, and the lognormal and Weibull variates, accurate and reference
# are the library's sampler with Real = float and Real = double.
SAMPLER_TABLES = [
    ('Sphere', SAMPLERS[:3], [('standard', 'standard'), ('accurate', 'accurate'), ('reference', 'reference')]),
    ('Normal (Gaussian)', NORMAL_SAMPLER, [('accurate', '`float`'), ('reference', '`double`')]),
    ('Normal (Gaussian) 2D', SAMPLERS[3:], [('standard', 'standard'), ('accurate', '`float`'), ('reference', '`double`')]),
    ('Normal (Gaussian) 3D', NORMAL_SAMPLER_3D, [('accurate', '`float`'), ('reference', '`double`')]),
    ('Exponential', EXPONENTIAL_SAMPLER, [('standard', 'standard'), ('accurate', 'accurate'), ('reference', 'reference')]),
    ('Gumbel', GUMBEL_SAMPLER, [('standard', 'standard'), ('accurate', 'accurate'), ('reference', 'reference')]),
    ('Lognormal', LOGNORMAL_SAMPLER, [('standard', 'standard'), ('accurate', '`float`'), ('reference', '`double`')]),
    ('Weibull', WEIBULL_SAMPLER, [('standard', 'standard'), ('accurate', '`float`'), ('reference', '`double`')]),
]
SAMPLER_STEPS = [('sample', 'generator, rejection and mapping'), ('batch', 'the same, all in one call'),
                 ('transform', 'the mapping alone')]
SAMPLER_CONTEXT = [
    ('generator', 'Generator alone, one pair'),
    ('DiscSampler', '`DiscSampler`: generator and rejection, no mapping'),
    ('std_normal_distribution', '`std::normal_distribution<float>`, two variates'),
    ('std_normal_distribution', '`std::normal_distribution<float>`, three variates', 'triple'),
    ('std_normal_distribution', '`std::normal_distribution<float>`, one variate', 'single'),
    ('std_exponential_distribution', '`std::exponential_distribution<float>`, one variate', 'single'),
    ('std_lognormal_distribution', '`std::lognormal_distribution<float>`, one variate', 'single'),
    ('std_weibull_distribution', '`std::weibull_distribution<float>`, shape 1.5, one variate', 'single'),
    ('std_extreme_value_distribution', '`std::extreme_value_distribution<float>`, one variate', 'single'),
]


def _cell(metrics, key):
    m = metrics.get(key)
    if not m:
        return '–'
    return f"{m['value']:.2f} {m['unit']}"


def _pair(p):
    """u32_to_f32 as `u32 → f32`; u64b31_to_f32, whose inputs are limited to 31 bits, as `u64` < 2^31 → `f32`."""
    a, b = p.split('_to_')
    a, _, bits = a.partition('b')
    return f'`{a}` < 2<sup>{bits}</sup> → `{b}`' if bits else f'`{a} → {b}`'


def _table(metrics, prefix, variants, pairs, size):
    head = '| Variant | ' + ' | '.join(_pair(p) for p in pairs) + ' |'
    rule = '|---|' + '---:|' * len(pairs)
    rows = [head, rule]
    for key, label in variants:
        cells = [_cell(metrics, f'{prefix}.{key}.{p}.{size}') for p in pairs]
        rows.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(rows)


def write_tables(key, data):
    meta = data['meta'].get('round_cast', {})
    fmeta = data['meta'].get('fixed_point', {})
    m = data['metrics']
    out = [f'# Benchmark results, {COMPILERS[key]}', '',
           f'<!-- Generated by tools/bench/run_benchmarks.py from {os.path.basename(results_file(METRICS, key))}: do not edit. -->', '',
           f"Measured {meta.get('date', '?')} with {meta.get('compiler', '?')} on "
           f"{meta.get('machine', '?')}. Time per element converted, best of 5 repetitions; "
           'lower is better. Inputs are uniformly random over the whole integer type, so almost '
           'every conversion needs rounding, unless a table says otherwise. See benchmarks/README.md for what each variant does.', '']
    for size, desc in SIZES:
        out += [f'## round_cast, {size} ({desc})', '',
                _table(m, 'round_cast', ROUND_VARIANTS, ROUND_PAIRS, size), '']
    for size, desc in SIZES:
        out += [f'## round_down_limited, {size} ({desc})', '',
                'Inputs are uniformly random below the limit in each column.', '',
                _table(m, 'limited', LIMITED_VARIANTS, LIMITED_PAIRS, size), '']
    for size, desc in SIZES:
        out += [f'## fixed_point_cast, {size} ({desc})', '',
                f"Measured {fmeta.get('date', '?')} with {fmeta.get('compiler', '?')} on {fmeta.get('machine', '?')}.", '',
                _table(m, 'fixed_point', FIXED_VARIANTS, FIXED_PAIRS, size), '']
    dmeta = data['meta'].get('transform', {})
    if any(k.startswith('transform.') for k in m):
        out += ['## Transforms', '',
                f"Measured {dmeta.get('date', '?')} with {dmeta.get('compiler', '?')}. Time per "
                'sample; – means the class has no such variant. Inputs are stratified over the range '
                'shown, in shuffled order. small, large and parallel are for plain x86-64. The other tables '
                'are for other platforms: an instruction set, with or without `-ffast-math`. language is '
                f'`std::exponential_distribution<float>`, from the {dmeta.get("library", "standard library of that compiler")}.', '']
        for size, desc in DIST_SIZES:
            if not any(k.startswith('transform.') and k.endswith('.' + size) for k in m):
                continue
            head = '| Class | Inputs | ' + ' | '.join(DIST_VARIANTS) + ' |'
            rows = [f'### {size} ({desc})', '', head, '|---|---|' + '---:|' * len(DIST_VARIANTS)]
            for c, inputs in DIST_CLASSES:
                cells = [_cell(m, f'transform.{c}.{v}.{size}') for v in DIST_VARIANTS]
                rows.append(f'| `{c}` | {inputs} | ' + ' | '.join(cells) + ' |')
            out += rows + ['']
    smeta = data['meta'].get('sampler', {})
    if any(k.startswith('sampling.') for k in m):
        out += ['## Samplers', '',
                f"Measured {smeta.get('date', '?')} with {smeta.get('compiler', '?')} on "
                f"{smeta.get('machine', '?')}. Time per direction, variate, or 2D or 3D point, on one "
                'thread, 1024 at a time. `standard` is the textbook formula in `float`. For directions on the sphere and hemisphere, and exponential and Gumbel variates, `accurate` is the '
                'library\'s sampler, and `reference` the formula in `double`, rounded once. For normal variates and points, and lognormal and Weibull variates, `float` and '
                '`double` are `NormalSampler<Real>`, `NormalSampler2D<Method, Real>`, `NormalSampler3D<Real>`, `LognormalSampler<Real>` and `WeibullSampler<Real>` with that type as `Real`. The default is `double`.', '']
        for size in ('small', *PLATFORMS):
            if not any(k.startswith('sampling.') and k.endswith('.' + size) for k in m):
                continue
            for step, desc in SAMPLER_STEPS:
                where = '' if size == 'small' else f'{PLATFORMS[size]}, '
                out += [f'### {where}{step} ({desc})', '']
                for first, samplers, versions in SAMPLER_TABLES:
                    rows = [f'| {label} | ' + ' | '.join(_cell(m, f'sampling.{c}.{v}.{step}.{size}') for v, _ in versions) + ' |'
                            for c, label in samplers if any(f'sampling.{c}.{v}.{step}.{size}' in m for v, _ in versions)]
                    if rows:  # directions have no batch form
                        out += [f'| {first} | ' + ' | '.join(h for _, h in versions) + ' |', '|---|' + '---:|' * len(versions), *rows, '']
        rows = ['### For comparison, x86-64', '', '| | Time |', '|---|---:|']
        rows += [f"| {label} | {_cell(m, f'sampling.{c}.{(*step, 'sample')[0]}.small')} |" for c, label, *step in SAMPLER_CONTEXT]
        out += rows + ['']
    path = results_file(TABLES, key)
    with open(path, 'w') as f:
        f.write('\n'.join(out))
    print(f'> {os.path.relpath(path, ROOT)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--only', action='append', choices=sorted(BENCHES), help='run only these benchmarks')
    ap.add_argument('--cxx', help='the C++ compiler to build with, such as clang++. Default: the one CMake picks')
    ap.add_argument('--build-dir', help='default: build/bench, or build/bench-<compiler> with --cxx')
    ap.add_argument('--binaries', help='use executables already built in this folder; build nothing')
    ap.add_argument('--tables-only', action='store_true', help='only rewrite the tables from metrics.json')
    args, bench_args = ap.parse_known_args()
    unknown = [a for a in bench_args if not a.startswith('--benchmark_')]
    if unknown:
        ap.error(f'unrecognized arguments: {" ".join(unknown)}')

    if not args.tables_only:
        wanted = list(args.only or DEFAULT)
        bindir = args.binaries
        if not bindir:
            build_dir = args.build_dir or os.path.join(
                ROOT, 'build', 'bench' + (f'-{os.path.basename(args.cxx)}' if args.cxx else ''))
            configure_and_build(build_dir, args.cxx)
            bindir = os.path.join(build_dir, 'benchmarks')
        when = {'date': datetime.date.today().strftime('%-d %b %Y'),
                'compiler': compiler(bindir),
                'machine': machine()}
        key = compiler_key(when['compiler'])
        data, path = {'meta': {}, 'metrics': {}}, results_file(METRICS, key)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
        library = standard_library(bindir)
        if library:
            when['library'] = library
        for name in wanted:
            exe = os.path.join(bindir, BENCHES[name][0])
            if not os.path.exists(exe) and os.path.exists(exe + '.exe'):
                exe += '.exe'
            if not os.path.exists(exe):
                print(f'{exe} not found; keeping the earlier {name} results')
                continue
            # A --benchmark_filter in bench_args comes later, so it replaces this one.
            part = [f'--benchmark_filter={f}' for f in BENCHES[name][2:]]
            results = run_gbench(exe, part + bench_args)
            if results is None:
                print(f'keeping the earlier {name} results')
                continue
            owns = BENCHES[name][1]
            results = [r for r in results if owns(r['id'])]
            if not results:
                print(f'keeping the earlier {name} results')
                continue
            if bench_args:  # e.g. a filter: replace only what was measured
                rerun = {r['id'] for r in results}
                data['metrics'] = {k: v for k, v in data['metrics'].items() if k not in rerun}
            else:
                data['metrics'] = {k: v for k, v in data['metrics'].items() if not owns(k)}
            for r in results:
                data['metrics'][r['id']] = {'value': r['value'], 'unit': r['unit']}
            data['meta'][name] = when
        data['metrics'] = dict(sorted(data['metrics'].items()))
        os.makedirs(RESULTS, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
            f.write('\n')
        print(f'{len(data["metrics"])} metrics in {os.path.relpath(path, ROOT)}')

    for key in COMPILERS:
        if os.path.exists(results_file(METRICS, key)):
            with open(results_file(METRICS, key)) as f:
                write_tables(key, json.load(f))
    return 0


if __name__ == '__main__':
    sys.exit(main())
