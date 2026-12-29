#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Run the GPU benchmark, record its results under the GPU's name, and rebuild the results page.

    python3 tools/bench/run_gpu_benchmarks.py             # on a machine with an NVIDIA GPU
    python3 tools/bench/run_gpu_benchmarks.py --dry-run   # needs nvcc but no GPU, and records nothing

It needs the CUDA Toolkit, CMake and a C++20 compiler that the toolkit supports, on Linux or Windows. On Windows, run it
from the "x64 Native Tools Command Prompt" of Visual Studio.

Writes benchmarks/results/gpu-<model>.json, with the timings and the accuracy of one GPU, and docs/index.html. Each GPU has
its own file, so a run replaces only the results of the same model. Commit both files. benchmarks/README.md says what
is measured. A dry run writes both in the build folder instead, with made-up timings, to check that everything works.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tools', 'docs')]
import build_docs  # noqa: E402
import run_benchmarks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--build-dir', default=os.path.join(ROOT, 'build', 'gpu'))
    ap.add_argument('--nvcc', help='the path of nvcc, if CMake does not find it')
    ap.add_argument('--cxx', help='the C++ compiler for nvcc to use, such as g++-13. Default: the one CMake picks')
    ap.add_argument('--dry-run', action='store_true', help='run a few inputs on the CPU, and record nothing')
    args = ap.parse_args()

    run_benchmarks.sh(['cmake', '-S', ROOT, '-B', args.build_dir, '-DCMAKE_BUILD_TYPE=Release',
                       '-DMMJ_NUMERICS_BUILD_GPU_BENCHMARKS=ON', '-DMMJ_NUMERICS_BUILD_TESTS=OFF',
                       f'-DCMAKE_CUDA_ARCHITECTURES={"80" if args.dry_run else "native"}',
                       *([f'-DCMAKE_CUDA_COMPILER={args.nvcc}'] if args.nvcc else []),
                       *([f'-DCMAKE_CXX_COMPILER={args.cxx}'] if args.cxx else [])])
    run_benchmarks.sh(['cmake', '--build', args.build_dir, '--config', 'Release', '--target', 'mmj_numerics_gpu_bench'])
    exe = [p for d in ('', 'Release') for e in ('', '.exe')
           for p in [os.path.join(args.build_dir, d, 'gpu_bench' + e)] if os.path.isfile(p)]
    raw = os.path.join(args.build_dir, 'gpu_bench.json')
    done = subprocess.run([exe[0], raw, *(['--dry-run'] if args.dry_run else [])])
    if done.returncode:
        sys.exit('The benchmark did not finish, so nothing was recorded.')
    with open(raw) as f:
        measured = json.load(f)

    gpu = measured['gpu'].removeprefix('NVIDIA ')
    data = {
        'meta': {'date': datetime.date.today().strftime('%d %b %Y').lstrip('0'),
                 'compiler': measured['compiler'],
                 'gpu': gpu,
                 'driver': f'driver for CUDA {measured["driver_cuda"]}',
                 'machine': run_benchmarks.machine()},
        'metrics': measured['metrics'],
        'accuracy': measured['accuracy'],
    }
    folder = args.build_dir if args.dry_run else run_benchmarks.RESULTS
    path = os.path.join(folder, 'gpu-' + re.sub(r'[^a-z0-9]+', '-', gpu.lower()).strip('-') + '.json')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write('\n')
    page = os.path.join(args.build_dir, 'index.html') if args.dry_run else build_docs.OUT
    with open(page, 'w', encoding='utf-8', newline='\n') as f:
        f.write(build_docs.build([path] if args.dry_run else build_docs.gpu_files()))
    print(f'> {os.path.relpath(path, ROOT)}\n> {os.path.relpath(page, ROOT)}')
    if not args.dry_run:
        print('Commit both files.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
