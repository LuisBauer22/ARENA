# Tutorials

| | Tutorial | Needs |
|-|----------|-------|
| 0 | [Inference notebook](../../notebooks/flare_mil_inference.ipynb): a trained MIL model on two example hours, from the input files to the attention map on the solar disk | this repository, a CPU, under a minute (`uv sync --group notebook`) |
| 1 | [The pipeline on the bundled sample data](01_sample_data.md): build the index, look at an input, train the AR-based MIL model and the per-AR model, evaluate, inspect attention | this repository, a CPU, a few minutes |
| 2 | [Training on the full dataset](02_full_data.md) (explanation only, the full data is not public): data layout, rebuilding all index files, training on a GPU / HTCondor cluster, cross-validation, attention on the solar disk | the SDO image data (`BZ_DATA_ROOT`), a GPU |

Before starting, install the environment with `uv sync` (see the [main README](../../README.md#setup)).
