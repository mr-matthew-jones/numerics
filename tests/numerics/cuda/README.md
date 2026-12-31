# CUDA tests, without a GPU

These tests need NVIDIA's compiler, `nvcc`, but no GPU. They are off by default:

```sh
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMMJ_NUMERICS_TEST_CUDA=ON   # CUDACXX=<path to nvcc> if it isn't on the PATH
cmake --build build/cuda && ctest --test-dir build/cuda -L cuda --output-on-failure
```

| Test | What it checks |
|---|---|
| `mmj_numerics_cuda_kernels` (build only) | Every function that kernels can call compiles for a GPU, without warnings. |
| `cuda.accuracy_test` | The instructions generated for the GPU, run on the CPU. Conversions must be exact, and transforms and samplers within their stated limits. |
| `cuda.round_cast_test` and others | The unit tests, compiled by nvcc and run on the CPU: the CPU side of a CUDA program. |
| `cuda.builtins_test` | CUDA's `normcdfinv` and `erfinv` on the CPU, against `Normal::reference`. |

`cuda.accuracy_test` uses [tools/cuda/ptx_to_cpp.py](../../../tools/cuda/ptx_to_cpp.py) to translate PTX, the form of the
code before NVIDIA's last compiler step, to C++. That file lists what can still differ on a real GPU. The
concentric samplers are compiled but not run this way, because the translator doesn't handle the general sine and cosine.

None of this measures speed. That needs a GPU: see [the benchmarks](../../../benchmarks/README.md#on-a-gpu).

## Using the headers in kernels

- Link `mmj::numerics` in CMake. It adds `--expt-relaxed-constexpr` for nvcc. Without CMake, pass that flag yourself.
- Define `NDEBUG` for release builds. Otherwise the `assert`s stay in the kernels.
- `sample(std::span, next)` of the samplers is for the CPU only. In a kernel, each thread draws one sample at a time.
- The defaults, `Normal::transform`, `NormalSampler<>`, `NormalSampler2D<>` and `NormalSampler3D<>`, compute in `double`, which is slow on consumer GPUs.
  `Normal::improved` `NormalSampler<float>`, `NormalSampler2D<Method, float>` and `NormalSampler3D<float>` use only `float`.
- In a CUDA source file, a CPU function that passes a CPU-only generator to a sampler works, but nvcc warns about it
  (20011 and 20014). Mark the generator `__host__ __device__` to avoid that.
