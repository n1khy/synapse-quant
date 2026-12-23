# synapse-quant

TypeScript quantization primitives, WGSL compute shaders, and minimal Python helpers for ternary (1.58-bit), INT2, INT4, NF4, INT8, and FP8 weights.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## What's Inside

All public TypeScript exports are re-exported from `src/index.ts`:

- **WebGPU Engine & Tensors**: `SynapseEngine`, `GemmOptions`, `TernaryTensor`, `TensorShape`, `BenchmarkSuite`, `BenchmarkResult`
- **WGSL Shaders**: `ternaryGemmShader`, `bitpackShader`, `INT4_GEMM_WGSL`, `INT2_GEMM_WGSL`
- **Quantizers & Packers**: `BitPacker`, `Int4Packer`, `Int2Packer`, `Nf4Packer`, `Fp8Format`, `BlockQuantizer` (`QuantizedBlockTensor`), `PerChannelInt8`
- **CPU Reference Kernels**: `CpuInt4Gemm`, `CpuInt4Gemv`, `TernaryDotProduct`
- **Calibration & Pipeline**: `SalienceEstimator` (AWQ), `ActivationQuantizer`, `SmoothScaleSolver` (SmoothQuant), `OutlierSplitter`, `ClipOptimizer`, `ScalarKMeans`, `UnifiedQuantPipeline` (`QuantPrecision`, `QuantPipelineResult`)
- **Metrics & Sizing**: `CosineSimilarity`, `QuantDistortion`, `VramCalculator`

Python helpers under `src/synapse_quant/`:

- `synapse_quant.quantize`: `calculate_scale`, `quantize_symmetric`, `get_version`
- `synapse_quant.dequantize`: `dequantize_symmetric`
- `synapse_quant.int4`: `dequantize_int4`

See [docs/QUANTIZATION_ARCHITECTURE.md](docs/QUANTIZATION_ARCHITECTURE.md) for the kernel layout notes.

## Build & Test

```bash
npm install
npm run build
npm test
```

Python tests (requires `numpy` and `pytest`):

```bash
PYTHONPATH=src pytest tests/
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
