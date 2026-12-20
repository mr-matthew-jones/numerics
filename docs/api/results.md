# Accuracy and timing results {#results}

The [results page](results.html) is interactive: pick a timing (in cache, 4M samples or all
threads) and an accuracy measure, and the comparison table and the chart of time against error
update. Each distribution class has its own tab with every statistic its accuracy sweep measured
and the source of each version. It is built by `tools/docs/build_docs.py` from
`benchmarks/results/metrics.json` and `docs/data/accuracy.json`.
