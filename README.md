# mojo_softmax

Quick Mojo project using `uv` and Mojo.

This ports the CUDA example's default fast-softmax idea to Mojo: a row-major
softmax that uses online normalization, the same max/divisor rescaling strategy
used by `SOFTMAX_VARIANT == 8` in `../FastSoftmax/kernels.cu`.

The original CUDA implementation is a GPU kernel. This project currently
includes a CPU validation harness for the ported algorithm.

## Run

```bash
cd mojo_softmax
uv sync
uv run mojo main.mojo
```

Source: https://www.modular.com/blog/translating-to-mojo-via-ai-agents
