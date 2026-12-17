# Unilateral Orbital Fracture Registration

Standalone Python tools for mask-initialized HU rigid registration, HU nonrigid registration, deformation visualization, and magnitude/Jacobian feature extraction.

## Install

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

## Input CSV

Columns: `patient_id,image_path,mask_path,fracture_side,enophthalmos`. See [example_subjects.csv](example_subjects.csv). Image/mask paths may be absolute or relative to the CSV. `fracture_side` is `left` or `right`; leave `enophthalmos` blank if unavailable. The outcome is not used to fit registration or calculate features.

## Registration

```bash
python registration.py --csv-file subjects.csv --output-dir results/registration --rigid-source hu --deformation-source hu --hu-min -1000 --hu-max 1000 --crop-size 96 --margin-mm 10 --hu-sigma-mm 1 --hu-roi-margin-mm 5 --rigid-iterations 100 --deform-iterations 50 --smoothing 1.5 --threads 4 --no-floor-visualization
```

The CT and orbital mask must share a 3D grid. Binary masks need exactly two disconnected components; labels 1/2 are also supported. Crops preserve native spacing and enlarge to retain both masks plus the margin. Right crops are mirrored. Both registration directions are fitted independently.

## Visualizations

```bash
python visualize_fields.py --registration-dir results/registration --output-dir results/field_images --both-directions --vector-scale 5
python visualize_displacement_grid.py --registration-dir results/registration --output-dir results/grid_images --grid-spacing-mm 5 --scale 1
python visualize_deformation_ct.py --registration-dir results/registration --output-dir results/ct_gallery
```

## Feature extraction

```bash
python extract_registration_features.py --registration-dir results/registration --csv-file subjects.csv --output-dir results/features --regions whole_field orbit
python extract_percentile_region_features.py --registration-dir results/registration --csv-file subjects.csv --output-dir results/features_p99 --region-percentile 99 --cutoff-mode per_subject
```

Outputs include numeric subject features, a column dictionary, and an annotated CSV. Features cover magnitude percentiles, fixed-threshold support volumes, Jacobian summaries, integrated pull-map expansion/compression, and orbital-mask volumes. Floor annotation regions and largest-component selection are optional.

## Interpretation and validation

Displacement fields use fixed-to-moving **pull** coordinates. Nonrigid residual features exclude rigid motion, crop centering and right mirroring. The Jacobian is `det(I + du/dx)`. Pull-map expansion/compression is not a direct measure of forward tissue motion. Whole-field features cover the entire saved crop, including air and padding. Features use raw deformation maps without PCA adjustment.

Tested in an isolated folder on one real case with full bidirectional HU registration, feature extraction and visualization; see [validation.json](validation.json). No patient data or model weights are included.

See [README.txt](README.txt) for full commands, outputs, feature definitions and coordinate conventions. [requirements-tested.txt](requirements-tested.txt) records the tested dependency versions. A portable source ZIP is provided as `orbital_registration_bundle.zip`.
