# Accuracy and timing results {#measurements}

The [results page](results.html) is interactive: pick a compiler (GCC or Clang), a platform (x86-64, AVX2 or AVX-512,
with or without `-ffast-math`), a timing (in cache, 4M samples or all threads) and an accuracy
measure, and the comparison table and the chart of time against error
update. Each distribution class has its own tab with every statistic its accuracy sweep measured
and the source of each version. It is built by `tools/docs/build_docs.py` from
`benchmarks/results/metrics.json` and `docs/data/accuracy.json`, and the files for Clang beside them.
