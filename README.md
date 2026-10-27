# cyltrace

GPU-accelerated reimplementation of the cylinder-correlation + filament-tracing
method of Rigort et al. (2012, *J. Struct. Biol.* 177:135–144), as shipped in
Amira's `Cylinder Correlation` and `Trace Correlation Lines` modules.

`cyltrace` is a working name.

## Install

```bash
conda create -n cyltrace python=3.12 pip
# Pick the torch CUDA build that matches your driver (driver 550 -> cu126 works)
/path/to/envs/cyltrace/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
/path/to/envs/cyltrace/bin/python -m pip install -e ".[dev]"
```

## Test

```bash
/path/to/envs/cyltrace/bin/python -m pytest
```
