ORBITAL REGISTRATION, VISUALIZATION AND DEFORMATION FEATURES

Self-contained Python source bundle. No images, patient records, masks, model weights or registration outputs are included. Install Python 3.10 or newer. Run commands from this folder.

INSTALL
python -m pip install -r requirements.txt

INPUT
Provide a CSV with patient_id,image_path,mask_path,fracture_side,enophthalmos. See example_subjects.csv (placeholder paths). enophthalmos is an outcome carried into feature tables; it is not used for registration or feature calculation. If unavailable, leave it blank. Paths for registration can be absolute or relative to the CSV. Use safe, unique patient folder IDs. fracture_side is left/right. CT and orbital mask must have the same 3D physical grid. Binary masks must have exactly two 6-connected components, or use separate labels 1/2. Sides are assigned from physical RAS X centroids.

1. MASK-INITIALIZED HU RIGID AND HU NONRIGID REGISTRATION
python registration.py --csv-file subjects.csv --output-dir results/registration --rigid-source hu --deformation-source hu --hu-min -1000 --hu-max 1000 --crop-size 96 --margin-mm 10 --hu-sigma-mm 1 --hu-roi-margin-mm 5 --rigid-iterations 100 --deform-iterations 50 --smoothing 1.5 --threads 4 --no-floor-visualization

Add --subjects EXAMPLE001 for one subject. Omit to process every row. Change HU bounds to choose a clipping window. Script defaults are legacy settings (mask-driven, minimum crop64, HU -200..300); use the full command above for the studied HU/96 configuration. Existing same-name outputs are overwritten; this runner has no resume mechanism.

Crops preserve native sampling, cover the orbital masks plus margin, and grow together in multiples of16 if96 is insufficient. Right crops are mirrored once. Output images use centered local orbital frames, not original patient-space coordinates. CT reorientation preserves source obliquity in sampled voxels, while local physical labels remove it. This bundle keeps the original algorithm.

Mask-centroid initialization is followed by multiresolution HU mean-squares Euler rigid registration (shrink4/2/1, smoothing2/1/0mm). HU intensities are clipped, normalized and smoothed. Diffeomorphic Demons estimates nonrigid residual displacement after rigid alignment, within a soft mask-union ROI. Displacement smoothing is1.5voxels, HU smoothing1mm, max update0.5. Separate left_to_right and right_to_left fits are saved; they are not exact inverses. Metadata selects intact_to_fractured_output.

Per direction: original fixed/moving CT and masks, initialized/rigid/nonrigid CT and masks, rigid/initial/total transforms, total and nonrigid vector fields, nonrigid magnitude and Jacobian, metrics.json and registration QC PNGs. Main folder: registration_summary.csv and index.html.

2. VISUALIZATION
python visualize_fields.py --registration-dir results/registration --output-dir results/field_images --both-directions --vector-scale 5
Individual axial/coronal/sagittal magnitude, Jacobian and vector PNGs (9 per direction). Default without --both-directions selects intact-to-fractured. Magenta is the fixed mask. Vectors display the in-plane components; magnitudes include all3 components. Jacobian display0..2; magnitude P99 scale varies per direction. Arrows are enlarged5x for visibility.

python visualize_displacement_grid.py --registration-dir results/registration --output-dir results/grid_images --grid-spacing-mm 5 --scale 1
Grid before/after residual displacement on original fractured CT/mask; actual displacement scale1.

python visualize_deformation_ct.py --registration-dir results/registration --output-dir results/ct_gallery
python visualize_outside_deformation.py --registration-dir results/registration --output-dir results/outside_gallery
These create CT comparison and inside/outside-mask galleries.

Optional orbital-floor plots: omit --no-floor-visualization during registration and supply --floor-dir floor_masks. Files must match CT basenames exactly. Floor labels:7=right remaining floor,8=right fracture,9=left remaining floor,10=left fracture. Floor masks only guide plots/optional feature regions, not registration optimization.

3. WHOLE-CROP AND ORBIT-MASK FEATURES
python extract_registration_features.py --registration-dir results/registration --csv-file subjects.csv --output-dir results/features --regions whole_field orbit --magnitude-thresholds 0.5 1 1.5 2 3 3.5 4 4.5 5 --jacobian-lower-thresholds 0.5 0.8 0.9 --jacobian-upper-thresholds 1.1 1.2 1.5

Features: magnitude/Jacobian mean, median(P50), SD, min/max, P5/P75/P95; magnitude P97.5/P99/P99.9 and above-percentile volumes; fixed magnitude/Jacobian threshold counts, mm3 volumes and fractions; magnitude>2mm conditional P95 and Jacobian integrated pull expansion/compression; original and warped orbital mask volumes for each independently fitted side.
Optional --high-displacement-largest-component --visualize-components selects largest component after magnitude>2mm for conditional features and plots. Use --component-connectivity 6/18/26. Other region features keep their original scope.
--regions orbit means the fixed FRACTURED orbital mask; --regions fracture means the orbital FLOOR FRACTURE annotation, requiring --floor-dir. Other optional regions: remaining_floor,whole_floor.

Feature outputs: registration_features.csv (numeric; use for analysis), feature_descriptions.csv (data dictionary), registration_features_with_descriptions.csv (description row immediately after header; pandas skiprows=[1]), extraction_config.json and README.txt.

4. FEATURES INSIDE A MAGNITUDE-PERCENTILE REGION
python extract_percentile_region_features.py --registration-dir results/registration --csv-file subjects.csv --output-dir results/features_p99 --region-percentile 99 --cutoff-mode per_subject
Threshold is calculated over each subject's entire saved field, then features are calculated only where magnitude strictly exceeds it. --cutoff-mode pooled uses the cohort-derived percentile instead; --fixed-threshold-mm overrides the percentile. Other included optional scripts: percentile_floor_intact_overlap.py, jacobian_percentile_overlap.py, magnitude_in_jacobian_regions.py. Use --help; they require orbital-floor masks.

INTERPRETATION
All deformation features in these scripts use RAW NONRIGID RESIDUAL fields, without PCA adjustment. Total displacement includes rigid alignment, but crop centering and initial right mirroring are excluded. Pull map: fixed position x samples moving position x+u(x). These vectors are sampling correspondences, not directly measured tissue motion. Magnitude=Euclidean norm of3 components in mm. Jacobian=det(I+du/dx), dimensionless. J>1 indicates pull-map expansion,0<J<1 pull-map compression; forward tissue interpretation reverses this. J<=0 indicates folding/noninvertibility. Integrated pull expansion=sum(max(J-1,0))*voxel_volume; compression=sum(max(1-J,0))*voxel_volume for positiveJ within the stated ROI. Threshold support volume instead counts selected voxels times voxel volume.
Whole_field means the ENTIRE SAVED CROP including air/padding, not fullCT or only registrationROI. Percentile-region support size is largely determined by its percentile. Fixed magnitude/Jacobian comparisons use >= / <= in the base extractor; percentile magnitude regions use strict >. Refer to feature_descriptions.csv for exact definitions. Independently warped mask occupancy volumes include resampling effects and are not biological tissue-volume measurements.

VALIDATION
See validation.json for isolated-run checks. The package does not require main.py, training code, PyTorch or MedicalNet. Use --help for all arguments. No PCA correction or prediction model is bundled.
