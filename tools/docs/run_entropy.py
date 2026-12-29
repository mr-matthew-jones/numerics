#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Measure the entropy of each distribution function's output, and record it in docs/data/entropy.json.

    python3 tools/docs/run_entropy.py                  # builds in build/entropy
    python3 tools/docs/run_entropy.py --cxx clang++    # with another compiler, in build/entropy-clang++

It takes a few minutes and about 4 GB of memory. See tools/docs/entropy.cpp for what is measured. Then run
tools/docs/build_docs.py, which puts the figures on the page of each class.
The results of a compiler other than GCC go in a file of their own, such as docs/data/entropy-clang.json.
"""
import argparse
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
TARGET = 'mmj_numerics_entropy'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--cxx', help='the C++ compiler to build with, such as clang++. Default: the one CMake picks')
    args = ap.parse_args()
    build = os.path.join(ROOT, 'build', 'entropy' + (f'-{os.path.basename(args.cxx)}' if args.cxx else ''))
    subprocess.run(['cmake', '-S', ROOT, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
                    *([f'-DCMAKE_CXX_COMPILER={args.cxx}'] if args.cxx else [])], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['cmake', '--build', build, '--config', 'Release', '--target', TARGET], check=True)
    name = TARGET + ('.exe' if os.name == 'nt' else '')
    program = next(p for p in (os.path.join(build, d, name) for d in ('', 'Release')) if os.path.exists(p))
    text = subprocess.run([program], check=True, stdout=subprocess.PIPE, text=True).stdout
    data = {'meta': {'date': datetime.date.today().strftime('%-d %b %Y'), 'compiler': run_benchmarks.compiler(build),
                     'machine': run_benchmarks.machine()},
            'functions': dict(sorted(json.loads(text).items()))}
    path = run_benchmarks.results_file(OUT, run_benchmarks.compiler_key(data['meta']['compiler']))
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)
        f.write('\n')
    print(f'{len(data["functions"])} functions, in {os.path.relpath(path, ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
