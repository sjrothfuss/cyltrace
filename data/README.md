# data/

Local only — everything here except this README is git-ignored.

## amira_reference/

Ground-truth outputs from Amira, used to validate cyltrace. One subdirectory
per dataset, e.g. `amira_reference/<dataset_name>/`, containing:

| File | Amira object | Format |
|---|---|---|
| `input.mrc` | Tomogram (cropped) fed to Cylinder Correlation | MRC (see caveats) |
| `*.CorrelationField.am` | Correlation field | AmiraMesh binary, `byte` |
| `*.OrientationField.am` | Orientation field | AmiraMesh binary, `ushort` |
| `*.CorrelationLines.am` | Traced lines (Spatial Graph) | AmiraMesh **ASCII** |
| `*.CorrelationLines.xml` | Spatial Graph Statistics (Nodes/Points/Segments) | Excel 2003 XML |
| `params.md` | Every port value on both modules | text |

Caveats seen in Amira exports:
- `input.mrc` from Amira has no `MAP` ID string (open with `permissive=True`),
  is mode 0 (int8) but holds **unsigned** bytes — reinterpret with `.view(np.uint8)`.
- Units may be mislabeled: check the voxel spacing from the `.am` BoundingBox.

Keep crops small (~200 × 200 × 100 voxels) so tests run in seconds.
