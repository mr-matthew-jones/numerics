#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Run the accuracy sweeps and record their statistics in docs/data/accuracy.json.

Each sweep (ctest label "accuracy") tries every input of a transform against its
double-precision reference. With MMJ_ACCURACY_JSON set, tests/numerics/support/accuracy_analysis.hpp
appends one JSON line per sweep; this script collects them, names each by class and variant, and
writes docs/data/accuracy.json for tools/docs/build_docs.py. The sweeps in platform_accuracy.cpp go
under "platforms", by platform (see cmake/platforms.cmake), and those of the samplers under "samplers". Sweeps that did not run, such as those for a
platform this processor lacks, keep their earlier results. On 64-bit Arm only platform_accuracy.cpp runs,
because the "functions" are the x86-64 results. The results of a compiler other than GCC go in a file of their
own, such as docs/data/accuracy-clang.json.

    python3 tools/docs/run_accuracy.py --build-dir build/release    # an existing Release build
    python3 tools/docs/run_accuracy.py --build-dir build/release --from-jsonl sweeps.jsonl   # only convert its output

The sweeps take tens of minutes. A Debug build is far slower; use Release.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
import run_benchmarks  # noqa: E402  (machine() and compiler())

OUT = os.path.join(ROOT, 'docs', 'data', 'accuracy.json')

# The name each sweep prints, and the function it measures.
NAMES = {
    'Cosine Hemisphere Standard': ('CosineHemisphere', 'standard'),
    'Cosine Hemisphere Improved': ('CosineHemisphere', 'improved'),
    'Cosine Hemisphere Accurate': ('CosineHemisphere', 'accurate'),
    'Exponential Language': ('Exponential', 'language'),
    'Exponential Standard': ('Exponential', 'standard'),
    'Exponential Accurate': ('Exponential', 'accurate'),
    'Gumbel Standard': ('Gumbel', 'standard'),
    'Gumbel Accurate': ('Gumbel', 'accurate'),
    'Lognormal Standard': ('Lognormal', 'standard'),
    'Lognormal Improved': ('Lognormal', 'improved'),
    'Lognormal Accurate': ('Lognormal', 'accurate'),
    'Normal Standard': ('Normal', 'standard'),
    'Normal Improved': ('Normal', 'improved'),
    'Normal Accurate': ('Normal', 'accurate'),
    'Normal Standard (Float Input)': ('NormalF', 'standard'),
    'Normal Accurate (Float Input)': ('NormalF', 'accurate'),
    'Normal Polar Scale Classical Standard': ('NormalPolarScaleClassical', 'standard'),
    'Normal Polar Scale Classical Accurate': ('NormalPolarScaleClassical', 'accurate'),
    'Normal Polar Scale Modified Standard': ('NormalPolarScaleModified', 'standard'),
    'Normal Polar Scale Modified Accurate': ('NormalPolarScaleModified', 'accurate'),
    'Uniform Hemisphere Standard': ('UniformHemisphere', 'standard'),
    'Uniform Hemisphere Improved': ('UniformHemisphere', 'improved'),
    'Uniform Hemisphere Accurate': ('UniformHemisphere', 'accurate'),
    'Uniform Hemisphere Standard (Float Input)': ('UniformHemisphereF', 'standard'),
    'Uniform Hemisphere Accurate (Float Input)': ('UniformHemisphereF', 'accurate'),
    'Uniform Hemisphere Complement Standard (Float Input)': ('UniformHemisphereComplementF', 'standard'),
    'Uniform Hemisphere Complement Accurate (Float Input)': ('UniformHemisphereComplementF', 'accurate'),
    'Uniform Sphere Standard': ('UniformSphere', 'standard'),
    'Uniform Sphere Improved': ('UniformSphere', 'improved'),
    'Uniform Sphere Accurate': ('UniformSphere', 'accurate'),
}


def convert(jsonl, build_dir):
    name = run_benchmarks.compiler(build_dir)
    path = run_benchmarks.results_file(OUT, run_benchmarks.compiler_key(name))
    earlier = {}
    if os.path.exists(path):
        with open(path) as f:
            earlier = json.load(f)
    records, platforms, samplers = {}, {}, {}
    with open(jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if 'sampler' in r:
                samplers.setdefault(r.pop('platform'), {})[r.pop('sampler')] = r
                continue
            if 'platform' in r:
                platforms.setdefault(r.pop('platform'), {})[r.pop('function')] = r
                continue
            sweep = r.pop('name')
            if sweep not in NAMES:
                print(f'warning: unknown sweep "{sweep}", skipped')
                continue
            cls, variant = NAMES[sweep]
            records[f'{cls}.{variant}'] = r
    meta = {'date': datetime.date.today().strftime('%-d %b %Y'),
            'compiler': name,
            'machine': run_benchmarks.machine()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    data = {
        'meta': meta if records else earlier.get('meta', meta),
        'functions': dict(sorted({**earlier.get('functions', {}), **records}.items())),
        'platform_meta': meta if platforms else earlier.get('platform_meta', {}),
        'platforms': {p: dict(sorted({**earlier.get('platforms', {}).get(p, {}), **platforms.get(p, {})}.items()))
                      for p in sorted({*earlier.get('platforms', {}), *platforms})},
        'sampler_meta': meta if samplers else earlier.get('sampler_meta', {}),
        'samplers': {p: dict(sorted({**earlier.get('samplers', {}).get(p, {}), **samplers.get(p, {})}.items()))
                     for p in sorted({*earlier.get('samplers', {}), *samplers})},
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)
        f.write('\n')
    print(f'{len(records)} sweeps, and {sum(map(len, platforms.values()))} on {len(platforms)} platforms, '
          f'and {sum(map(len, samplers.values()))} of samplers, in {os.path.relpath(path, ROOT)}')
    if not records:
        return 0   # only the platforms were run
    missing = sorted(f'{c}.{v}' for c, v in NAMES.values() if f'{c}.{v}' not in records)
    if missing:
        print('missing: ' + ', '.join(missing))
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--build-dir', required=True, help='a configured and built Release build folder')
    ap.add_argument('--from-jsonl', help='convert this file of sweep records; run nothing')
    args = ap.parse_args()
    if args.from_jsonl:
        return convert(args.from_jsonl, args.build_dir)
    with tempfile.NamedTemporaryFile('r', suffix='.jsonl', delete=False) as f:
        path = f.name
    try:
        env = dict(os.environ, MMJ_ACCURACY_JSON=path)
        subprocess.run(['ctest', '--test-dir', args.build_dir, '-L', 'accuracy', '--output-on-failure',
                        *(['-R', 'platform_accuracy'] if run_benchmarks.ARM else [])],
                       env=env, check=False)
        return convert(path, args.build_dir)
    finally:
        os.unlink(path)


if __name__ == '__main__':
    sys.exit(main())
