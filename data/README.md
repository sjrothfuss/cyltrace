# data/

Local only — everything here except this README is git-ignored.

## amira_reference/

Ground-truth outputs from Amira, used to validate cyltrace. One subdirectory
per dataset, e.g. `amira_reference/<dataset_name>/`, containing:

| File | Amira object | Save as |
|---|---|---|
| `input.mrc` | Tomogram (cropped) fed to Cylinder Correlation | MRC |
| `correlation.am` | `*.CorrelationField` | AmiraMesh (binary OK) |
| `orientation.am` | `*.OrientationField` | AmiraMesh (binary OK) |
| `lines.am` | `*.CorrelationLines` (Spatial Graph) | AmiraMesh **ASCII** |
| `lines_stats.csv` | Spatial Graph Statistics → Segment Statistics | CSV |
| `params.txt` | Every port value on both modules (or the `.py`/`.hx` that ran them) | text |

Keep crops small (~200 × 200 × 100 voxels) so tests run in seconds.
