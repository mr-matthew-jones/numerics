#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Measure the entropy of each distribution function's output, and record it in docs/data/entropy.json.

    python3 tools/docs/run_entropy.py    # builds in build/entropy

It takes a few minutes and about 4 GB of memory. See tools/docs/entropy.cpp for what is measured. Then run
tools/docs/build_docs.py, which puts the figures on the page of each class.
"""
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'bench'))
import run_benchmarks  # noqa: E402  (machine() and compiler())

OUT = os.path.join(ROOT, 'docs', 'data', 'entropy.json')
BUILD = os.path.join(ROOT, 'build', 'entropy')
TARGET = 'mmj_numerics_entropy'


def main():
    subprocess.run(['cmake', '-S', ROOT, '-B', BUILD, '-DCMAKE_BUILD_TYPE=Release'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['cmake', '--build', BUILD, '--config', 'Release', '--target', TARGET], check=True)
    name = TARGET + ('.exe' if os.name == 'nt' else '')
    program = next(p for p in (os.path.join(BUILD, d, name) for d in ('', 'Release')) if os.path.exists(p))
    text = subprocess.run([program], check=True, stdout=subprocess.PIPE, text=True).stdout
    data = {'meta': {'date': datetime.date.today().strftime('%-d %b %Y'), 'compiler': run_benchmarks.compiler(BUILD),
                     'machine': run_benchmarks.machine()},
            'functions': dict(sorted(json.loads(text).items()))}
    with open(OUT, 'w') as f:
        json.dump(data, f, indent=1)
        f.write('\n')
    print(f'{len(data["functions"])} functions, in {os.path.relpath(OUT, ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
