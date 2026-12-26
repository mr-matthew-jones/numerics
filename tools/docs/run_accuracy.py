#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Run the accuracy sweeps and record their statistics in docs/data/accuracy.json.

Each sweep (ctest label "accuracy") tries every input of a distribution function against its
double-precision reference. With MMJ_ACCURACY_JSON set, tests/numerics/support/accuracy_analysis.hpp
appends one JSON line per sweep; this script collects them, names each by class and variant, and
writes docs/data/accuracy.json for tools/docs/build_docs.py.

    python3 tools/docs/run_accuracy.py --build-dir build/release    # an existing Release build
    python3 tools/docs/run_accuracy.py --from-jsonl sweeps.jsonl     # only convert earlier output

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
    'Exponential Standard': ('Exponential', 'standard'),
    'Exponential Accurate': ('Exponential', 'accurate'),
    'Normal Polar Classical Standard': ('NormalPolarClassical', 'standard'),
    'Normal Polar Classical Accurate': ('NormalPolarClassical', 'accurate'),
    'Normal Polar Modified Standard': ('NormalPolarModified', 'standard'),
    'Normal Polar Modified Accurate': ('NormalPolarModified', 'accurate'),
    'Uniform Hemisphere Standard': ('UniformHemisphere', 'standard'),
    'Uniform Hemisphere Improved': ('UniformHemisphere', 'improved'),
    'Uniform Hemisphere Accurate': ('UniformHemisphere', 'accurate'),
    'Uniform Hemisphere Standard (Float Input)': ('UniformHemisphereFloat', 'standard'),
    'Uniform Hemisphere Accurate (Float Input)': ('UniformHemisphereFloat', 'accurate'),
    'Reverse Circle Standard Float Input': ('UniformHemisphereReverseFloat', 'standard'),
    'Reverse Circle Accurate Float Input': ('UniformHemisphereReverseFloat', 'accurate'),
    'Uniform Sphere Standard': ('UniformSphere', 'standard'),
    'Uniform Sphere Improved': ('UniformSphere', 'improved'),
    'Uniform Sphere Accurate': ('UniformSphere', 'accurate'),
}


def convert(jsonl, build_dir):
    records = {}
    with open(jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            name = r.pop('name')
            if name not in NAMES:
                print(f'warning: unknown sweep "{name}", skipped')
                continue
            cls, variant = NAMES[name]
            records[f'{cls}.{variant}'] = r
    meta = {'date': datetime.date.today().strftime('%-d %b %Y'),
            'compiler': run_benchmarks.compiler(build_dir) if build_dir else '?',
            'machine': run_benchmarks.machine()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump({'meta': meta, 'functions': dict(sorted(records.items()))}, f, indent=1)
        f.write('\n')
    print(f'{len(records)} sweeps in {os.path.relpath(OUT, ROOT)}')
    missing = sorted(f'{c}.{v}' for c, v in NAMES.values() if f'{c}.{v}' not in records)
    if missing:
        print('missing: ' + ', '.join(missing))
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--build-dir', help='a configured and built Release build folder')
    ap.add_argument('--from-jsonl', help='convert this file of sweep records; run nothing')
    args = ap.parse_args()
    if args.from_jsonl:
        return convert(args.from_jsonl, args.build_dir)
    if not args.build_dir:
        ap.error('give --build-dir or --from-jsonl')
    with tempfile.NamedTemporaryFile('r', suffix='.jsonl', delete=False) as f:
        path = f.name
    try:
        env = dict(os.environ, MMJ_ACCURACY_JSON=path)
        subprocess.run(['ctest', '--test-dir', args.build_dir, '-L', 'accuracy', '--output-on-failure'],
                       env=env, check=False)
        return convert(path, args.build_dir)
    finally:
        os.unlink(path)


if __name__ == '__main__':
    sys.exit(main())
