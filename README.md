# cyltrace

GPU-accelerated reimplementation of the cylinder-correlation + filament-tracing
method of Rigort et al. (2012, *J. Struct. Biol.* 177:135–144) and Weber et al.
(2012, *J. Struct. Biol.* 178:129–138), as shipped in Amira's
`Cylinder Correlation` and `Trace Correlation Lines` modules.

`cyltrace` is a working name.

**Status:** tracing (step 2) reproduces Amira's `Trace Correlation Lines` on
reference data. Cylinder correlation (step 1) is not implemented yet — use
Amira's correlation and orientation fields as input. See
[docs/algorithm_notes.md](docs/algorithm_notes.md).

## Install

```bash
conda create -n cyltrace python=3.12 pip
# Pick the torch CUDA build that matches your driver (driver 550 -> cu126 works)
/path/to/envs/cyltrace/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
/path/to/envs/cyltrace/bin/python -m pip install -e ".[dev]"
```

## Trace lines from Amira fields (headless)

Export `*.CorrelationField` and `*.OrientationField` from Amira's Cylinder
Correlation module as uncompressed AmiraMesh, then:

```bash
cyltrace trace \
    --correlation tomo.CorrelationField.am \
    --orientation tomo.OrientationField.am \
    -o tomo.CorrelationLines.am \
    --min-seed 70 --min-continuation 55 \
    --cone-length 150 --cone-angle 20 --min-step 0.1 \
    --direction-coefficient 0.3 --min-distance 25 --min-length 360 \
    --device cuda:0
```

Options map one-to-one onto Amira's *Trace Correlation Lines* ports; lengths
are in the input files' units. The output opens in Amira as a spatial graph.

From Python:

```python
from cyltrace.io.amira import read_lattice, orientation_code_table
from cyltrace.trace import TraceParameters, trace_lines

corr = read_lattice("tomo.CorrelationField.am")
orient = read_lattice("tomo.OrientationField.am")
params = TraceParameters(min_seed_correlation=70, min_continuation_quality=55,
                         search_cone_length=150, search_cone_angle=20,
                         min_distance=25, min_length=360)
lines = trace_lines(corr.data, orient.data, orientation_code_table(), params,
                    voxel_size=float(corr.voxel_size[0]), device="cuda:0")
```

## Test

```bash
/path/to/envs/cyltrace/bin/python -m pytest
```

Tests against Amira reference outputs run when `data/amira_reference/` is
present (see [data/README.md](data/README.md)) and are skipped otherwise.

## License

MIT — see [LICENSE](LICENSE).
