"""Extract whole-field or mask-region magnitude/Jacobian features and volumes.

python extract_registration_features.py
python extract_registration_features.py --regions whole_field
python extract_registration_features.py --magnitude-thresholds 0.5 1 2 3 --jacobian-lower-thresholds 0.8 0.9 --jacobian-upper-thresholds 1.1 1.2
python extract_registration_features.py --regions fracture whole_floor orbit

No registration or model is fitted. Fields are NONRIGID PULL maps after rigid
alignment. Thresholds are descriptive, not clinical cutoffs. The annotated CSV
has a description row after its header; use the numeric CSV for analysis.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import label, generate_binary_structure

from fracture_deformation_overlap import crop_label

ROOT = Path(__file__).resolve().parent


def threshold_name(value):
    return format(value, ".8g").replace(".", "p").replace("-", "minus")


def region_features(magnitude, jacobian, roi, voxel_volume, prefix, args):
    """Return a numeric feature mapping plus human-readable column definitions."""
    features, descriptions = {}, {}
    m, j = magnitude[roi], jacobian[roi]
    n = len(m)
    if n == 0:
        raise ValueError(f"Empty measurement region: {prefix}")

    def add(name, value, description):
        key = f"{prefix}_{name}"
        features[key] = value
        descriptions[key] = f"Within {prefix}: {description}"

    add("voxel_count", n, "number of ROI voxels (voxels).")
    add("volume_mm3", float(n*voxel_volume), "ROI voxel count multiplied by physical voxel volume (mm³).")
    for name, values, unit in (("magnitude", m, "mm"), ("jacobian", j, "unitless")):
        for suffix, value, definition in (
            ("mean", values.mean(), "arithmetic mean"),
            ("median", np.median(values), "median"),
            ("std", values.std(), "population standard deviation, ddof=0"),
            ("min", values.min(), "minimum"),
            ("max", values.max(), "maximum"),
            ("p05", np.percentile(values, 5), "5th percentile, linear interpolation"),
            ("p75", np.percentile(values, 75), "75th percentile, linear interpolation"),
            ("p95", np.percentile(values, 95), "95th percentile, linear interpolation")):
            add(f"{name}_{suffix}" + ("_mm" if name == "magnitude" else ""), float(value),
                f"{definition} of {'nonrigid pull-vector magnitude' if name == 'magnitude' else 'nonrigid pull-map Jacobian determinant'} ({unit}).")
    add("jacobian_mean_abs_deviation_from_1", float(np.abs(j-1).mean()), "mean |J−1| (unitless).")
    positive = j > 0
    add("jacobian_mean_abs_log_positive", float(np.abs(np.log(j[positive])).mean()) if positive.any() else None,
        "mean |ln(J)| using only positive Jacobians; blank if no positive values (unitless).")

    def volumes(stem, selected, definition):
        count = int(selected.sum())
        add(stem+"_voxel_count", count, f"number of voxels where {definition} (voxels).")
        add(stem+"_volume_mm3", float(count*voxel_volume), f"volume where {definition}, count × voxel volume (mm³).")
        add(stem+"_fraction", count/n, f"fraction of ROI voxels where {definition}, count / ROI count (0–1).")

    for threshold in args.magnitude_thresholds:
        volumes(f"magnitude_ge_{threshold_name(threshold)}mm", m >= threshold, f"magnitude ≥ {threshold:g} mm")
    for percentile in (97.5, 99, 99.9):
        threshold = float(np.percentile(m, percentile))
        name = threshold_name(percentile)
        add(f"magnitude_p{name}_mm", threshold,
            f"{percentile:g}th percentile of magnitude in this region, linear interpolation (mm); threshold for the corresponding exceedance volume.")
        volumes(f"magnitude_ge_p{name}", m >= threshold,
                f"magnitude ≥ this subject's regional P{percentile:g} threshold; ties may retain more than {100-percentile:g}% of voxels")
    for threshold in args.jacobian_lower_thresholds:
        volumes(f"jacobian_le_{threshold_name(threshold)}", j <= threshold, f"pull Jacobian J ≤ {threshold:g}")
    for threshold in args.jacobian_upper_thresholds:
        volumes(f"jacobian_ge_{threshold_name(threshold)}", j >= threshold, f"pull Jacobian J ≥ {threshold:g}")
    for threshold in args.jacobian_deviation_thresholds:
        volumes(f"jacobian_abs_deviation_ge_{threshold_name(threshold)}", np.abs(j-1) >= threshold,
                f"|J−1| ≥ {threshold:g}")
    volumes("jacobian_nonpositive", j <= 0, "J ≤ 0, indicating folding/singular local mapping; QC flag")
    return features, descriptions


def largest_component(mask, connectivity=6):
    components, count = label(mask, structure=generate_binary_structure(3, {6:1,18:2,26:3}[connectivity]))
    if not count:
        return np.zeros_like(mask, dtype=bool), 0
    sizes = np.bincount(components.ravel()); sizes[0] = 0
    # Equal-size ties resolve to the first component in array scan order.
    return components == int(sizes.argmax()), int(count)


def high_displacement_features(magnitude, jacobian, voxel_volume, roi=None):
    """Strict magnitude > threshold ROI; integrated positive-J pull volume change."""
    if roi is None:
        roi = magnitude > 2.0
    elif roi.shape != magnitude.shape or np.any(roi & ~(magnitude > 2.0)):
        raise ValueError("Selected high-displacement ROI must be a subset of magnitude >2 mm")
    m, j = magnitude[roi], jacobian[roi]
    n = len(m)
    positive = j > 0
    features = {
        "magnitude_gt_2mm_region_voxel_count": n,
        "magnitude_gt_2mm_region_volume_mm3": float(n*voxel_volume),
        "magnitude_gt_2mm_region_p95_magnitude_mm": float(np.percentile(m,95)) if n else None,
        "magnitude_gt_2mm_region_expansion_voxel_count": int((j>1).sum()),
        "magnitude_gt_2mm_region_expansion_support_volume_mm3": float((j>1).sum()*voxel_volume),
        "magnitude_gt_2mm_region_compression_voxel_count": int(((j>0)&(j<1)).sum()),
        "magnitude_gt_2mm_region_compression_support_volume_mm3": float(((j>0)&(j<1)).sum()*voxel_volume),
        "magnitude_gt_2mm_region_jacobian_expansion_volume_mm3": float(np.maximum(j[positive]-1,0).sum()*voxel_volume),
        "magnitude_gt_2mm_region_jacobian_compression_volume_mm3": float(np.maximum(1-j[positive],0).sum()*voxel_volume),
        "magnitude_gt_2mm_region_nonpositive_jacobian_voxel_count": int((j<=0).sum()),
    }
    definitions = [
        "Number of voxels in the whole saved field with nonrigid magnitude strictly >2 mm; no floor mask.",
        "Physical volume of the magnitude >2 mm region: selected voxel count × voxel volume (mm³).",
        "95th percentile of magnitudes ONLY among whole-field voxels with magnitude >2 mm; blank for empty ROI (mm).",
        "Number of magnitude >2 mm voxels with pull Jacobian J>1.",
        "Volume occupied by magnitude >2 mm voxels with J>1: count × voxel volume (mm³); not integrated volume change.",
        "Number of magnitude >2 mm voxels with 0<J<1; nonpositive J excluded.",
        "Volume occupied by magnitude >2 mm voxels with 0<J<1: count × voxel volume (mm³); not integrated volume change.",
        "Integrated pull-map expansion: voxel_volume × sum(max(J−1,0)) in magnitude >2 mm ROI, positive J only (mm³). Not forward intact-tissue expansion.",
        "Integrated pull-map compression: voxel_volume × sum(max(1−J,0)) in magnitude >2 mm ROI, positive J only (mm³). Not forward intact-tissue compression.",
        "Magnitude >2 mm voxels with J<=0 (folding/singularity); excluded from expansion/compression integration. Nonzero count flags unreliable mapping.",
    ]
    return features, dict(zip(features, definitions))


def visualize_component_selection(magnitude, thresholded, selected, reference, registration, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    output.mkdir(parents=True, exist_ok=True)
    for name, array in (("magnitude_gt_2mm_mask",thresholded),("largest_component_mask",selected)):
        image = sitk.GetImageFromArray(array.transpose(2,1,0).astype(np.uint8)); image.CopyInformation(reference)
        sitk.WriteImage(image,str(output/f"{name}.nii.gz"))
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(registration/'fixed_ct.nii.gz'))).transpose(2,1,0)
    if ct.shape != magnitude.shape:
        raise ValueError("CT/field shapes differ")
    peak = np.unravel_index(np.argmax(np.where(selected,magnitude,-1)),magnitude.shape) if selected.any() else tuple(v//2 for v in magnitude.shape)
    fig=Figure(figsize=(11,13));FigureCanvasAgg(fig);axes=fig.subplots(3,2)
    upper=max(float(magnitude.max()),2.01)
    for row,(axis,name) in enumerate(((2,'Axial'),(1,'Coronal'),(0,'Sagittal'))):
        c,m,b,a=[np.take(x,peak[axis],axis=axis).T for x in (ct,magnitude,thresholded,selected)]
        for col,mask in enumerate((b,a)):
            ax=axes[row,col];ax.imshow(c,origin='lower',cmap='gray',vmin=-500,vmax=500)
            heat=ax.imshow(np.ma.masked_where(~mask,m),origin='lower',cmap='inferno',vmin=2,vmax=upper,alpha=0.75)
            if mask.min()<0.5<mask.max():ax.contour(mask,levels=[0.5],colors=['cyan'],linewidths=0.7)
            ax.set_title(f"{name}: {'all magnitude >2 mm' if col==0 else 'largest connected component'}")
            ax.set_xticks([]);ax.set_yticks([])
    color=fig.add_axes([0.93,0.25,0.012,0.5]);fig.colorbar(heat,cax=color,label='Nonrigid pull magnitude (mm)')
    fig.suptitle(f"{output.name}: before / after connected-component selection\n"
                 f"Whole-field selected voxels: {thresholded.sum():,} → {selected.sum():,}")
    fig.text(0.5,0.025,'Same slices and color scale; slices pass through the peak within the retained component.\n'
             'No floor-mask filtering. Components may include weakly constrained locations outside the HU ROI.',ha='center',fontsize=9)
    fig.subplots_adjust(left=0.02,right=0.89,top=0.91,bottom=0.08,wspace=0.05,hspace=0.13)
    fig.savefig(output/'component_selection.png',dpi=140);fig.clear()


def orbital_volume_features(folder, direction):
    """Summarize both source orbits and their independently registered masks."""
    selected = folder/direction
    reverse = folder/("left_to_right" if direction == "right_to_left" else "right_to_left")
    paths = {
        "fractured_orbit_before": selected/"fixed_mask.nii.gz",
        "intact_orbit_before": selected/"moving_mask.nii.gz",
        "intact_orbit_after": selected/"warped_mask.nii.gz",
        "fractured_orbit_after": reverse/"warped_mask.nii.gz",
    }
    features, descriptions = {}, {}
    for name, path in paths.items():
        image = sitk.ReadImage(str(path))
        array = sitk.GetArrayFromImage(image)
        if image.GetDimension() != 3 or not np.isfinite(array).all():
            raise ValueError(f"Invalid orbital mask: {path}")
        count = int((array > 0).sum())
        voxel_volume = float(abs(np.linalg.det(np.array(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing()))))
        volume = count*voxel_volume
        frame = ("source cropped orbital mask before registration" if name.endswith("before") else
                 "intact mask warped onto the fractured target grid using intact-to-fractured registration" if name.startswith("intact") else
                 "fractured mask warped onto the intact target grid using the separately estimated reverse registration; not the unchanged fixed target mask")
        for suffix, value, unit in (("voxel_count", count, "voxels"), ("volume_mm3", volume, "mm³"), ("volume_ml", volume/1000, "mL")):
            features[f"{name}_{suffix}"] = value
            descriptions[f"{name}_{suffix}"] = f"Volume of {frame} ({unit}); nonzero mask voxels, nearest-neighbor warping."
    for side in ("fractured", "intact"):
        before, after = features[f"{side}_orbit_before_volume_mm3"], features[f"{side}_orbit_after_volume_mm3"]
        features[f"{side}_orbit_volume_change_mm3"] = after-before
        features[f"{side}_orbit_volume_change_percent"] = 100*(after/before-1) if before else None
        descriptions[f"{side}_orbit_volume_change_mm3"] = f"{side.capitalize()} warped mask volume minus its own source mask volume (mm³); includes grid sampling effects."
        descriptions[f"{side}_orbit_volume_change_percent"] = f"100 × (after/before−1) for {side} mask volume; blank if source mask is empty."
    return features, descriptions


def extract_subject(case, args):
    subject = case["patient_id"]
    folder = args.registration_dir / subject
    metadata = json.loads((folder / "registration_metadata.json").read_text())
    side = case["fracture_side"].lower()
    if side != metadata["fracture_side"]:
        raise ValueError(f"CSV/registration fracture side mismatch: {subject}")
    direction = f"{'left' if side == 'right' else 'right'}_to_{side}"
    if metadata["intact_to_fractured_output"] != direction:
        raise ValueError(f"Intact-to-fractured direction mismatch: {subject}")
    registration = folder / direction
    images = {k: sitk.ReadImage(str(registration/f"{k}.nii.gz")) for k in
              ("fixed_mask", "nonrigid_magnitude_mm", "nonrigid_pull_jacobian")}
    reference = images["fixed_mask"]
    for image in images.values():
        if image.GetSize() != reference.GetSize() or any(not np.allclose(getattr(image, f)(), getattr(reference, f)())
                for f in ("GetOrigin", "GetSpacing", "GetDirection")):
            raise ValueError(f"Nonmatching feature grids: {subject}")
    magnitude = sitk.GetArrayFromImage(images["nonrigid_magnitude_mm"]).transpose(2, 1, 0)
    jacobian = sitk.GetArrayFromImage(images["nonrigid_pull_jacobian"]).transpose(2, 1, 0)
    if not np.isfinite(magnitude).all() or not np.isfinite(jacobian).all() or (magnitude < 0).any():
        raise ValueError(f"Nonfinite fields or negative magnitudes: {subject}")
    voxel_volume = float(abs(np.linalg.det(np.array(reference.GetDirection()).reshape(3, 3) @ np.diag(reference.GetSpacing()))))
    regions = dict(whole_field=np.ones(magnitude.shape, dtype=bool),
                   orbit=sitk.GetArrayFromImage(reference).transpose(2, 1, 0) > 0)
    fracture = remaining = None
    fracture_total = remaining_total = None
    needs_floor = bool(set(args.regions) & {"fracture", "remaining_floor", "whole_floor"})
    if needs_floor:
        floor = nib.as_closest_canonical(nib.load(args.floor_dir/Path(case["image_path"]).name))
        if not np.allclose(floor.affine, metadata["canonical_source_affine"], atol=1e-4):
            raise ValueError(f"Floor/source affine mismatch: {subject}")
        labels = np.asarray(floor.dataobj)
        fracture, fracture_total = crop_label(labels, 8 if side == "right" else 10, metadata)
        remaining, remaining_total = crop_label(labels, 7 if side == "right" else 9, metadata)
        regions.update(fracture=fracture, remaining_floor=remaining, whole_floor=fracture | remaining)
    settings = metadata["arguments"]
    relevant = {k: settings.get(k) for k in ("rigid_source", "deformation_source", "hu_min", "hu_max", "hu_sigma_mm",
                "hu_roi_margin_mm", "rigid_iterations", "deform_iterations", "smoothing", "crop_size", "margin_mm")}
    row = dict(patient_id=subject, enophthalmos=int(case["enophthalmos"]) if case.get("enophthalmos", "").strip() else None, fracture_side=side,
               registration_direction=direction, rigid_source=settings.get("rigid_source", "mask"),
               deformation_source=settings.get("deformation_source", "mask"),
               hu_clip_min=settings.get("hu_min"), hu_clip_max=settings.get("hu_max"),
               registration_settings_id=hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:12],
               voxel_volume_mm3=voxel_volume, source_fracture_voxel_count=fracture_total,
               fracture_crop_coverage=float(fracture.sum()/fracture_total) if fracture_total else None,
               source_remaining_floor_voxel_count=remaining_total,
               remaining_floor_crop_coverage=float(remaining.sum()/remaining_total) if remaining_total else None)
    descriptions = dict(patient_id="Subject identifier.", enophthalmos="CSV outcome: 1=enophthalmos, 0=no enophthalmos; not used to calculate features.",
        fracture_side="Fractured anatomical side from clinical CSV.", registration_direction="Moving intact orbit to fixed fractured orbit; fields are pull maps on fixed grid.",
        rigid_source="Rigid optimization source: mask distance or HU.", deformation_source="Nonrigid optimization source: mask distance or HU.",
        hu_clip_min="HU clipping lower bound used by registration.", hu_clip_max="HU clipping upper bound used by registration.",
        registration_settings_id="Hash of registration settings for identifying mixed acquisition/processing settings; not a predictor.",
        voxel_volume_mm3="Absolute determinant of direction × spacing matrix (mm³ per voxel).",
        source_fracture_voxel_count="Fracture voxel count before registration crop, on resampled 1mm CT grid.",
        fracture_crop_coverage="Fraction of source fracture voxels included in field crop; 1=complete coverage.",
        source_remaining_floor_voxel_count="Remaining ipsilateral floor voxel count on source CT grid.",
        remaining_floor_crop_coverage="Fraction of remaining ipsilateral floor voxels included in field crop.")
    if not needs_floor:
        for key in ("source_fracture_voxel_count", "fracture_crop_coverage", "source_remaining_floor_voxel_count", "remaining_floor_crop_coverage"):
            row.pop(key); descriptions.pop(key)
    volumes, volume_definitions = orbital_volume_features(folder, direction)
    row.update(volumes); descriptions.update(volume_definitions)
    thresholded = magnitude > 2.0
    largest_only = getattr(args,"high_displacement_largest_component",False)
    selected, component_count = largest_component(thresholded,getattr(args,"component_connectivity",6))
    high_roi = selected if largest_only else thresholded
    row.update(high_displacement_region="largest_component" if largest_only else "all_above_threshold",
               high_displacement_threshold_mm=2.0, high_displacement_component_count=component_count,
               high_displacement_connectivity=getattr(args,"component_connectivity",6),
               high_displacement_preselection_voxel_count=int(thresholded.sum()))
    descriptions.update(high_displacement_region="Selection used for magnitude_gt_2mm_region_* features.",
        high_displacement_threshold_mm="Strict lower magnitude threshold: magnitude >2 mm.",
        high_displacement_component_count="Number of connected components in the whole-field magnitude >2 mm region before selection.",
        high_displacement_connectivity="3D component connectivity: 6=face neighbors, 18=face/edge, 26=face/edge/corner.",
        high_displacement_preselection_voxel_count="All whole-field magnitude >2 mm voxels before component selection.")
    high_features, high_definitions = high_displacement_features(magnitude, jacobian, voxel_volume,high_roi)
    if largest_only:
        high_definitions={k:v+" Computed ONLY within the largest connected component of magnitude >2 mm; ties use first array-scan component." for k,v in high_definitions.items()}
    row.update(high_features); descriptions.update(high_definitions)
    if getattr(args,"visualize_components",False):
        visualize_component_selection(magnitude,thresholded,selected,reference,registration,args.output_dir/subject)
    for region in args.regions:
        features, definitions = region_features(magnitude, jacobian, regions[region], voxel_volume, region, args)
        row.update(features); descriptions.update(definitions)
    return row, descriptions


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registration-dir", type=Path, default=ROOT/"checkpoints/orbital_registration_hu_rigid_hu")
    parser.add_argument("--csv-file", type=Path, default=ROOT/"patient_level_data_with_orbital_volumes_dataset007.csv")
    parser.add_argument("--floor-dir", type=Path, default=ROOT/"Dataset007_Orbit_iso_orbital_floor_mask")
    parser.add_argument("--output-dir", type=Path, help="Default folder separates whole-field and mask-based extractions")
    parser.add_argument("--regions", nargs="+", choices=("whole_field", "fracture", "remaining_floor", "whole_floor", "orbit"), default=["whole_field"],
                        help="whole_field (default) includes every saved crop voxel without floor-mask filtering")
    parser.add_argument("--magnitude-thresholds", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5])
    parser.add_argument("--jacobian-lower-thresholds", type=float, nargs="+", default=[0.5, 0.8, 0.9])
    parser.add_argument("--jacobian-upper-thresholds", type=float, nargs="+", default=[1.1, 1.2, 1.5])
    parser.add_argument("--jacobian-deviation-thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.5])
    parser.add_argument("--high-displacement-largest-component",action="store_true",help="Use only largest connected component of magnitude >2mm for conditional P95 and Jacobian volume features")
    parser.add_argument("--component-connectivity",type=int,choices=(6,18,26),default=6)
    parser.add_argument("--visualize-components",action="store_true",help="Save before/after component masks and CT visualizations plus HTML gallery")
    args = parser.parse_args()
    if args.visualize_components and not args.high_displacement_largest_component:
        parser.error("--visualize-components requires --high-displacement-largest-component")
    for name in ("magnitude_thresholds", "jacobian_lower_thresholds", "jacobian_upper_thresholds", "jacobian_deviation_thresholds"):
        values = getattr(args, name)
        if not all(np.isfinite(v) and v >= 0 for v in values):
            parser.error("Thresholds must be finite and nonnegative")
        setattr(args, name, sorted(set(values)))
    args.regions = list(dict.fromkeys(args.regions))
    if args.output_dir is None:
        name = "registration_features_whole_field_hu_rigid_hu" if args.regions == ["whole_field"] else "registration_features_hu_rigid_hu"
        args.output_dir = ROOT/"checkpoints"/name
        if args.high_displacement_largest_component:
            args.output_dir=args.output_dir.with_name(args.output_dir.name+'_largest_component')
    with args.csv_file.open(newline="", encoding="utf-8-sig") as stream:
        cases = list(csv.DictReader(stream))
    if not cases or len({c["patient_id"] for c in cases}) != len(cases):
        raise ValueError("Need nonempty CSV with unique patient IDs")
    rows, descriptions = [], None
    for case in cases:
        row, definitions = extract_subject(case, args)
        if descriptions is not None and definitions != descriptions:
            raise ValueError("Inconsistent feature definitions")
        rows.append(row); descriptions = definitions
        print(f"Extracted {case['patient_id']} ({len(rows)}/{len(cases)})", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    write_csv(args.output_dir/"registration_features.csv", rows, columns)
    # Explicitly annotated version: description row follows the column header.
    write_csv(args.output_dir/"registration_features_with_descriptions.csv", [descriptions, *rows], columns)
    write_csv(args.output_dir/"feature_descriptions.csv", [dict(feature=k, description=descriptions[k]) for k in columns],
              ["feature", "description"])
    (args.output_dir/"extraction_config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if args.visualize_components:
        import html
        page=['<!doctype html><html><head><meta charset="utf-8"><title>Magnitude component selection</title><style>body{font-family:Arial;margin:24px}img{max-width:100%}</style></head><body>',
              f'<h1>Magnitude >2 mm: before and after largest component selection</h1><p>Connectivity: {args.component_connectivity}. No floor-mask filtering.</p>']
        for case in cases:
            pid=html.escape(case['patient_id']);page.append(f'<h2>{pid}</h2><img loading="lazy" src="{pid}/component_selection.png" alt="{pid} component selection">')
        page.append('</body></html>');(args.output_dir/'index.html').write_text('\n'.join(page),encoding='utf-8')
    (args.output_dir/"README.txt").write_text(
        "registration_features.csv: one numeric subject row per subject; use for analysis.\n"
        "registration_features_with_descriptions.csv: header, description row, then subject rows. Pandas: read_csv(..., skiprows=[1]).\n"
        "feature_descriptions.csv: column-by-column data dictionary.\n"
        f"Selected regions: {', '.join(args.regions)}. Default whole_field uses every saved crop voxel, with no floor mask.\n"
        "Whole-field summaries include air/padding and weakly constrained regions outside the HU registration ROI; crop sizes may vary by subject. This is the entire saved crop, not the full original CT.\n"
        "Fields are nonrigid residual PULL maps; they exclude mirroring, crop centering and rigid motion.\n"
        "J is unitless and describes fixed-to-moving local volume mapping; not forward tissue volume change.\n"
        "Threshold volumes are count × voxel volume; fractions use ROI voxel count. Cutoffs are descriptive.\n"
        "Magnitude/Jacobian p75 columns are 75th percentiles. --magnitude-thresholds controls magnitude >= threshold voxel counts, mm³ volumes and fractions.\n"
        "magnitude_gt_2mm_region_* uses the whole-field ROI magnitude strictly >2 mm, independently of --regions. P95 is computed within this selected ROI.\n"
        f"High-displacement component selection: {'largest component' if args.high_displacement_largest_component else 'all voxels above threshold'}; connectivity {args.component_connectivity}. Whole-field and other region summaries remain separately named; only magnitude_gt_2mm_region_* uses the high-displacement selection.\n"
        "Jacobian-derived expansion = sum(max(J-1,0))*voxel_volume; compression = sum(max(1-J,0))*voxel_volume, positive J only within magnitude >2 mm. Support volumes count affected voxels instead. These are pull-map changes, not forward tissue volume changes. Empty ROI yields zero volumes and blank P95.\n"
        "magnitude_ge_p97p5, magnitude_ge_p99 and magnitude_ge_p99p9 columns count magnitudes >= each subject's regional percentile threshold. Thresholds in mm are also saved. For whole_field, every crop voxel contributes to the percentile. Ties can exceed nominal 2.5%, 1% or 0.1%; these relative volumes are largely determined by ROI size.\n"
        "Orbital mask volumes: before = source crop; intact after = intact warped to fractured; fractured after = fractured warped to intact using reverse registration. The fixed target itself is unchanged. These after volumes are in different target grids; changes include nearest-neighbor discretization and possible crop clipping.\n"
        "Do not use identifiers, outcomes, QC/provenance fields as imaging predictors. Fit scaling/feature selection within CV.\n")
    print(f"Saved {len(rows)} subjects, {len(columns)} columns to {args.output_dir}")


if __name__ == "__main__":
    main()
