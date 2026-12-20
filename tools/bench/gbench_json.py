# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2025-2026 Matthew Jones
"""Turn Google Benchmark JSON output (--benchmark_out) into metric records.

The benchmarks follow the conventions in benchmarks/gbench.hpp: each is named by its metric,
repeats with a "min" aggregate, and reports either the counter per_op (seconds per operation,
recorded in the benchmark's time unit) or the counter value (with its unit as the label).

    python3 tools/bench/gbench_json.py out.json       # print the metrics it holds
"""
import json
import sys

SCALE = {'ns': 1e9, 'us': 1e6, 'ms': 1e3, 's': 1.0}


def _metric_name(run_name):
    # run_name is "<metric>/repeats:5/real_time" and so on: metric names have no '/'.
    return run_name.split('/')[0]


def best_runs(data):
    """The run that stands for each benchmark: its "min" aggregate, else its only run."""
    runs = {}
    for b in data.get('benchmarks', []):
        if b.get('error_occurred') or b.get('skipped'):
            continue
        name = _metric_name(b.get('run_name', b['name']))
        if b.get('run_type') == 'aggregate':
            if b.get('aggregate_name') == 'min':
                runs[name] = b
        elif name not in runs:
            runs[name] = b
    return runs


def _unit_and_value(run):
    if 'per_op' in run:
        unit = run.get('time_unit', 'ns')
        return unit, run['per_op'] * SCALE[unit]
    if 'value' in run:
        return run.get('label', ''), run['value']
    raise ValueError(f'{run["name"]}: neither a per_op nor a value counter')


def records(data):
    """[{'id', 'value', 'unit'}] for every benchmark, in metrics.json units, to 4 significant
    digits."""
    out = []
    for name, run in best_runs(data).items():
        unit, value = _unit_and_value(run)
        unit = 'pct' if unit.startswith('%') else unit.split('/')[0].split(' ')[0]
        out.append({'id': name, 'value': float(f'{value:.4g}'), 'unit': unit})
    return out


def load(path):
    with open(path) as f:
        return json.load(f)


if __name__ == '__main__':
    for r in records(load(sys.argv[1])):
        print(f"{r['id']:70} {r['value']:>12g} {r['unit']}")
