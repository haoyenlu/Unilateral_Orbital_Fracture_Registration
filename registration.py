"""Mask- or HU-guided mirrored orbital registration (SimpleITK).

python registration.py --subjects OFC001
python registration.py
python registration.py --deformation-source hu
python registration.py --rigid-source hu --deformation-source hu --hu-min -200 --hu-max 300

Right is mirrored first. Rigid alignment uses signed mask distance maps by
default; --rigid-source hu uses mask-centroid initialization then HU optimization.
Nonrigid registration uses mask distance maps (default) or CT HU with --deformation-source hu.
HU inputs are clipped, smoothed and compared in a shared soft orbital ROI.
Displacement stays in mm; hu_difference_before/after.nii.gz are separate
fixed-minus-moving HU difference maps on the fixed grid.
CTs are warped afterwards. Both directions are estimated
independently. The intact-to-fractured output is selected using fracture_side.
Floor-label/deformation QC panels are generated automatically from --floor-dir;
these floor labels are visualization-only. Use --no-floor-visualization to skip.
Outputs live in centered LOCAL orbital frames, not original patient coordinates.
Displacements are resampling/PULL maps: fixed point x -> moving point x+u(x).
They exclude the initial right mirroring and crop recentering. A reverse fit is
NOT an exact inverse. Mask-based deformation describes shape correspondence,
not measured tissue motion or recovered pre-injury anatomy.
Dependencies: numpy scipy nibabel SimpleITK matplotlib
"""
import argparse
import csv
import html
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from mask_utils import orbital_mask_array

ROOT = Path(__file__).resolve().parent


def local_image(array, spacing):
    image = sitk.GetImageFromArray(np.ascontiguousarray(array.transpose(2, 1, 0)))
    image.SetSpacing(tuple(float(v) for v in spacing))
    # Local RAS array axes represented using ITK's LPS physical convention.
    direction = np.diag([-1., -1., 1.])
    image.SetDirection(direction.ravel().tolist())
    image.SetOrigin((-direction @ ((np.array(array.shape)-1)*spacing/2)).tolist())
    return image


def prepare(case, args):
    ct = nib.as_closest_canonical(nib.load(case["image"]))
    label = nib.as_closest_canonical(nib.load(case["mask"]))
    if ct.ndim != 3 or ct.shape != label.shape or not np.allclose(ct.affine, label.affine, atol=1e-3):
        raise ValueError("Image/mask must be matching 3D grids")
    mask = orbital_mask_array(label, case["patient_id"])
    spacing = nib.affines.voxel_sizes(ct.affine)
    positions = {v: np.where(mask == v) for v in (1, 2)}
    centers = {v: nib.affines.apply_affine(ct.affine, [c.mean() for c in positions[v]])[0] for v in positions}
    left, right = sorted(centers, key=centers.get)
    margin = np.ceil(args.margin_mm/spacing).astype(int)
    bounds = {v: (np.array([c.min() for c in positions[v]])-margin,
                  np.array([c.max()+1 for c in positions[v]])+margin) for v in positions}
    side = int(np.ceil(max(args.crop_size, *(int((hi-lo).max()) for lo, hi in bounds.values()))/16)*16)
    data = np.asarray(ct.dataobj, dtype=np.float32)
    outputs, metadata = {}, {}
    for name, v in (("left", left), ("right", right)):
        low, high = bounds[v]
        start = low-(side-(high-low))//2
        end = start+side
        a, b = np.maximum(start, 0), np.minimum(end, ct.shape)
        region = tuple(slice(int(x), int(y)) for x, y in zip(a, b))
        padding = tuple((int(x-y), int(z-w)) for x, y, z, w in zip(a, start, end, b))
        crop = np.pad(data[region], padding, constant_values=-1000)
        orbital_mask = np.pad((mask[region] == v).astype(np.uint8), padding)
        if name == "right":
            crop, orbital_mask = np.flip(crop, 0), np.flip(orbital_mask, 0)
        outputs[name] = (local_image(crop, spacing), local_image(orbital_mask, spacing))
        metadata[name] = dict(mask_component=int(v), canonical_crop_start=start.tolist(), mirrored=name == "right")
    metadata.update(crop_size=side, spacing_mm=spacing.tolist(), canonical_source_affine=ct.affine.tolist(),
                    frame="Centered local orbital RAS axes encoded in LPS physical coordinates; source obliquity removed from coordinate labels, not resampled",
                    source_units=ct.header.get_xyzt_units()[0])
    return outputs, metadata


def sdf(mask):
    distance = sitk.SignedMaurerDistanceMap(mask, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    return sitk.Clamp(distance, lowerBound=-10, upperBound=10)


def hu_roi_weight(fixed_mask, moving_mask_aligned, margin_mm):
    spacing = np.asarray(fixed_mask.GetSpacing())
    radius = np.ceil(margin_mm/spacing).astype(int).tolist()
    roi = sitk.BinaryDilate(sitk.Cast((fixed_mask > 0) | (moving_mask_aligned > 0), sitk.sitkUInt8), radius)
    weight = sitk.SmoothingRecursiveGaussian(sitk.Cast(roi, sitk.sitkFloat32), 1.0)
    weight = sitk.Clamp(weight, lowerBound=0, upperBound=1)
    return weight


def hu_intensity(ct, args):
    normalized = (sitk.Clamp(ct, lowerBound=args.hu_min, upperBound=args.hu_max)-args.hu_min)/(args.hu_max-args.hu_min)
    if args.hu_sigma_mm > 0:
        normalized = sitk.SmoothingRecursiveGaussian(normalized, args.hu_sigma_mm)
    return normalized


def hu_registration_inputs(fixed_ct, moving_aligned, fixed_mask, moving_mask_aligned, args):
    weight = hu_roi_weight(fixed_mask, moving_mask_aligned, args.hu_roi_margin_mm)
    return hu_intensity(fixed_ct, args)*weight, hu_intensity(moving_aligned, args)*weight


def mask_centroid_initialization(fixed_mask, moving_mask):
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(fixed_mask)
    fixed_center = np.array(stats.GetCentroid(1))
    stats.Execute(moving_mask)
    moving_center = np.array(stats.GetCentroid(1))
    initial = sitk.Euler3DTransform()
    initial.SetCenter(fixed_center.tolist())
    # Pull map: sample the moving centroid at the fixed centroid.
    initial.SetTranslation((moving_center-fixed_center).tolist())
    return initial


def dice(a, b):
    a, b = sitk.GetArrayViewFromImage(a) > 0, sitk.GetArrayViewFromImage(b) > 0
    return float(2*np.logical_and(a, b).sum()/(a.sum()+b.sum()))


def physical_jacobian(field):
    """det(I+du/dx) with derivatives in physical coordinates, including direction."""
    values = sitk.GetArrayFromImage(field)
    derivative = np.empty((*values.shape[:3], 3, 3), dtype=np.float64)
    for component in range(3):
        for axis in range(3):
            derivative[..., component, axis] = np.gradient(values[..., component], axis=2-axis)
    grid = np.array(field.GetDirection()).reshape(3, 3) @ np.diag(field.GetSpacing())
    jacobian = np.linalg.det(derivative @ np.linalg.inv(grid) + np.eye(3))
    result = sitk.GetImageFromArray(jacobian.astype(np.float32))
    result.CopyInformation(field)
    return result


def register(fixed_ct, fixed_mask, moving_ct, moving_mask, output, args):
    output.mkdir(parents=True, exist_ok=True)
    fixed, moving = sdf(fixed_mask), sdf(moving_mask)
    initial = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                               sitk.CenteredTransformInitializerFilter.GEOMETRY)
    rigid_source = getattr(args, "rigid_source", "mask")
    if rigid_source == "hu":
        initial = mask_centroid_initialization(fixed_mask, moving_mask)
        rigid_fixed, rigid_moving = hu_intensity(fixed_ct, args), hu_intensity(moving_ct, args)
    else:
        rigid_fixed, rigid_moving = fixed, moving
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMeanSquares()
    method.SetMetricFixedMask(sitk.BinaryDilate(fixed_mask, [5]*3))
    if rigid_source == "hu":
        radius = np.ceil(args.hu_roi_margin_mm/np.array(fixed_mask.GetSpacing())).astype(int).tolist()
        method.SetMetricFixedMask(sitk.BinaryDilate(fixed_mask, radius))
        method.SetMetricMovingMask(sitk.BinaryDilate(moving_mask, radius))
        method.SetShrinkFactorsPerLevel([4, 2, 1])
        method.SetSmoothingSigmasPerLevel([2, 1, 0])
        method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsGradientDescent(learningRate=0.5, numberOfIterations=args.rigid_iterations,
                                         convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    if rigid_source == "hu":
        method.SetOptimizerAsRegularStepGradientDescent(learningRate=0.5, minStep=1e-4,
            numberOfIterations=args.rigid_iterations, relaxationFactor=0.5, gradientMagnitudeTolerance=1e-8)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(initial, inPlace=False)
    rigid = method.Execute(rigid_fixed, rigid_moving)
    if method.GetMetricNumberOfValidPoints() == 0 or not np.isfinite(method.GetMetricValue()):
        raise RuntimeError("Rigid registration failed: no valid intensity/mask overlap or nonfinite metric")
    initialized_ct = sitk.Resample(moving_ct, fixed_ct, initial, sitk.sitkLinear, -1000.)
    initialized_mask = sitk.Resample(moving_mask, fixed_mask, initial, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    rigid_ct = sitk.Resample(moving_ct, fixed_ct, rigid, sitk.sitkLinear, -1000.)
    aligned = sitk.Resample(moving, fixed, rigid, sitk.sitkLinear, 10.)
    source = getattr(args, "deformation_source", "mask")
    if source == "hu":
        rigid_ct = sitk.Resample(moving_ct, fixed_ct, rigid, sitk.sitkLinear, -1000.)
        aligned_mask = sitk.Resample(moving_mask, fixed_mask, rigid, sitk.sitkNearestNeighbor, 0)
        deform_fixed, deform_moving = hu_registration_inputs(fixed_ct, rigid_ct, fixed_mask, aligned_mask, args)
    else:
        deform_fixed, deform_moving = fixed, aligned
    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(args.deform_iterations)
    demons.SetStandardDeviations(args.smoothing)
    if source == "hu":
        demons.SetMaximumUpdateStepLength(0.5)
    residual = demons.Execute(deform_fixed, deform_moving)
    displacement_transform = sitk.DisplacementFieldTransform(sitk.Image(residual))
    # Composite applies residual first, then rigid: moving(T_rigid(T_residual(x))).
    total = sitk.CompositeTransform([rigid, displacement_transform])
    total.FlattenTransform()
    field = sitk.TransformToDisplacementField(total, sitk.sitkVectorFloat64, fixed.GetSize(),
                                             fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection())
    warped_ct = sitk.Resample(moving_ct, fixed_ct, total, sitk.sitkLinear, -1000.)
    warped_mask = sitk.Resample(moving_mask, fixed_mask, total, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    rigid_mask = sitk.Resample(moving_mask, fixed_mask, rigid, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    magnitude = sitk.VectorMagnitude(residual)
    jacobian = physical_jacobian(residual)
    for name, image in dict(fixed_ct=fixed_ct, fixed_mask=fixed_mask, moving_ct=moving_ct,
                            moving_mask=moving_mask, warped_ct=warped_ct, warped_mask=warped_mask,
                            initialized_ct=initialized_ct, initialized_mask=initialized_mask,
                            rigid_ct=rigid_ct, rigid_mask=rigid_mask,
                            hu_difference_before=fixed_ct-moving_ct, hu_difference_after=fixed_ct-warped_ct,
                            pull_field_total_mm=field, pull_field_nonrigid_mm=residual,
                            nonrigid_magnitude_mm=magnitude, nonrigid_pull_jacobian=jacobian).items():
        sitk.WriteImage(image, str(output / f"{name}.nii.gz"))
    sitk.WriteTransform(total, str(output / "pull_transform.h5"))
    sitk.WriteTransform(rigid, str(output / "rigid_pull_transform.tfm"))
    sitk.WriteTransform(initial, str(output / "initial_pull_transform.tfm"))
    roi = sitk.GetArrayFromImage(fixed_mask) > 0
    magnitudes, determinants = sitk.GetArrayFromImage(magnitude)[roi], sitk.GetArrayFromImage(jacobian)[roi]
    fixed_hu = sitk.GetArrayFromImage(fixed_ct)[roi]
    moving_hu = sitk.GetArrayFromImage(moving_ct)[roi]
    warped_hu = sitk.GetArrayFromImage(warped_ct)[roi]
    rigid_hu = sitk.GetArrayFromImage(sitk.Resample(moving_ct, fixed_ct, rigid, sitk.sitkLinear, -1000.))[roi]
    metrics = dict(dice_before=dice(fixed_mask, moving_mask), dice_after_rigid=dice(fixed_mask, rigid_mask),
                   dice_after_deformation=dice(fixed_mask, warped_mask),
                   mean_nonrigid_mm=float(magnitudes.mean()), p95_nonrigid_mm=float(np.percentile(magnitudes, 95)),
                   max_nonrigid_mm=float(magnitudes.max()), mean_pull_jacobian=float(determinants.mean()),
                   nonpositive_jacobian_fraction=float((determinants <= 0).mean()),
                   deformation_source=source,
                   rigid_source=rigid_source,
                   initialization="mask centroids" if rigid_source == "hu" else "image-grid geometry",
                   dice_after_initialization=dice(fixed_mask, initialized_mask),
                   hu_mae_after_initialization=float(np.abs(fixed_hu-sitk.GetArrayFromImage(initialized_ct)[roi]).mean()),
                   hu_mae_before=float(np.abs(fixed_hu-moving_hu).mean()),
                   hu_mae_after_rigid=float(np.abs(fixed_hu-rigid_hu).mean()),
                   hu_mae_after_deformation=float(np.abs(fixed_hu-warped_hu).mean()),
                   rigid_stop=method.GetOptimizerStopConditionDescription(),
                   direction="PULL: fixed/local destination x -> moving/local source x+u(x)",
                   jacobian_note="Residual pull-map Jacobian on fixed grid; not forward intact-tissue volume change")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_qc(fixed_ct, fixed_mask, moving_mask, warped_mask, magnitude, output)
    plot_stage_qc(fixed_ct, fixed_mask, initialized_ct, rigid_ct, warped_ct, magnitude, output, args)
    return metrics


def plot_stage_qc(fixed, mask, initialized, rigid, warped, magnitude, output, args):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    images = [sitk.GetArrayFromImage(i).transpose(2, 1, 0) for i in (fixed, initialized, rigid, warped, magnitude)]
    roi = sitk.GetArrayFromImage(mask).transpose(2, 1, 0) > 0
    centers = [int(np.rint(v.mean())) for v in np.where(roi)]
    upper = max(float(np.percentile(images[4][roi], 99)), 0.1)
    fig = Figure(figsize=(12, 15)); FigureCanvasAgg(fig)
    axes = fig.subplots(5, 3)
    hu_min, hu_max = getattr(args, "hu_min", -200), getattr(args, "hu_max", 300)
    for col, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        slices = [np.take(a, centers[axis], axis=axis).T for a in images]
        for row in range(5):
            ax = axes[row, col]
            ax.imshow(slices[row if row < 4 else 0], origin="lower", cmap="gray", vmin=hu_min, vmax=hu_max)
            if row == 4:
                heat = ax.imshow(np.ma.masked_where(slices[4] < 0.01, slices[4]), origin="lower", cmap="inferno", alpha=0.65, vmin=0, vmax=upper)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(plane)
            if col == 0:
                ax.set_ylabel(["Fixed target CT", "Moving CT after initialization", "Moving CT after rigid", "Moving CT after nonrigid", "Nonrigid displacement on target"][row])
    color = fig.add_axes([0.94, 0.09, 0.012, 0.15]); fig.colorbar(heat, cax=color, label="Pull magnitude (mm)")
    fig.suptitle(f"{getattr(args, 'rigid_source', 'mask').upper()} rigid → {getattr(args, 'deformation_source', 'mask').upper()} nonrigid\nHU clip and display window: {hu_min:g} to {hu_max:g}")
    fig.text(0.5, 0.02, "Local mirrored/crop-centered frame. Nonrigid magnitude excludes initialization and rigid motion; not measured tissue motion.", ha="center", fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.91, top=0.94, bottom=0.05, wspace=0.03, hspace=0.08)
    fig.savefig(output / "registration_stages.png", dpi=130); fig.clear()


def plot_qc(ct, fixed_mask, before, after, magnitude, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 8)); FigureCanvasAgg(fig)
    axes = fig.subplots(3, 3)
    arrays = [sitk.GetArrayFromImage(i).transpose(2, 1, 0) for i in (ct, fixed_mask, before, after, magnitude)]
    for col, (axis, name) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        slices = [np.take(a, a.shape[axis]//2, axis=axis).T for a in arrays]
        for row, moving in ((0, slices[2]), (1, slices[3])):
            ax = axes[row, col]
            ax.imshow(slices[0], cmap="gray", origin="lower", vmin=-200, vmax=300)
            for image, color in ((slices[1], "lime"), (moving, "red")):
                if image.min() < 0.5 < image.max():
                    ax.contour(image, levels=[0.5], colors=[color], linewidths=0.8)
            ax.set_title(f"{name}: {'before' if row == 0 else 'after'}")
            ax.axis("off")
        heat = axes[2, col].imshow(slices[4], origin="lower", cmap="magma", vmin=0)
        axes[2, col].set_title("Residual pull displacement (mm)"); axes[2, col].axis("off")
        fig.colorbar(heat, ax=axes[2, col], shrink=0.7)
    fig.suptitle("Green: fixed mask; red: moving mask. Local centered/mirrored orbital frames.")
    fig.tight_layout(); fig.savefig(output / "registration_qc.png", dpi=150)
    fig.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv-file", type=Path, default=ROOT / "patient_level_data_with_orbital_volumes_dataset007.csv")
    p.add_argument("--output-dir", type=Path, help="Results folder; default folder name separates rigid/deformation methods")
    p.add_argument("--deformation-source", choices=("mask", "hu"), default="mask",
                   help="Mask shape (default), or HU intensity after rigid alignment")
    p.add_argument("--rigid-source", choices=("mask", "hu"), default="mask",
                   help="Mask-distance rigid (default), or mask-centroid initialization followed by HU-optimized rigid")
    p.add_argument("--hu-min", type=float, default=-200)
    p.add_argument("--hu-max", type=float, default=300)
    p.add_argument("--hu-sigma-mm", type=float, default=1.0, help="HU smoothing sigma; 0 disables")
    p.add_argument("--hu-roi-margin-mm", type=float, default=5.0, help="Margin of shared soft HU-registration ROI")
    p.add_argument("--floor-dir", type=Path, default=ROOT / "Dataset007_Orbit_iso_orbital_floor_mask",
                   help="Floor masks matching CT filenames, used for side-by-side QC visualization only")
    p.add_argument("--no-floor-visualization", action="store_true", help="Skip orbital-floor visualization")
    p.add_argument("--jacobian-lower-thresholds",type=float,nargs="+",default=[0.5,0.8,0.9],help="QC plots only: J <= thresholds")
    p.add_argument("--jacobian-upper-thresholds",type=float,nargs="+",default=[1.1,1.2,1.5],help="QC plots only: J >= thresholds")
    p.add_argument("--subjects", nargs="+", help="Patient IDs; omitted processes every CSV subject")
    p.add_argument("--crop-size", type=int, default=64, help="Minimum cube side; grows to fit both masks plus margin")
    p.add_argument("--margin-mm", type=float, default=10)
    p.add_argument("--rigid-iterations", type=int, default=100)
    p.add_argument("--deform-iterations", type=int, default=50)
    p.add_argument("--smoothing", type=float, default=1.5, help="Demons displacement smoothing sigma in voxels")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.output_dir is None:
        name = "orbital_registration_hu" if args.deformation_source == "hu" else "orbital_registration"
        if args.rigid_source == "hu":
            name = f"orbital_registration_hu_rigid_{args.deformation_source}"
        args.output_dir = ROOT / "checkpoints" / name
    if min(args.rigid_iterations, args.deform_iterations, args.threads) < 1 or args.crop_size < 16 or args.margin_mm < 0 or args.smoothing <= 0:
        p.error("Invalid registration settings")
    if args.hu_max <= args.hu_min or args.hu_sigma_mm < 0 or args.hu_roi_margin_mm < 0:
        p.error("Need HU max > min, smoothing and ROI margin >=0")
    if any(not np.isfinite(t) or t<0 for t in args.jacobian_lower_thresholds+args.jacobian_upper_thresholds):
        p.error("Jacobian visualization thresholds must be finite and nonnegative")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    with args.csv_file.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.subjects and set(args.subjects)-{r["patient_id"] for r in rows}:
        raise ValueError("Requested subjects not found in CSV")
    if not args.no_floor_visualization:
        for row in rows:
            if args.subjects and row["patient_id"] not in args.subjects:
                continue
            path = args.floor_dir / Path(row["image_path"]).name
            if not path.is_file():
                raise FileNotFoundError(f"Missing floor mask {path}; set --floor-dir or --no-floor-visualization")
    summary = []
    for row in rows:
        if args.subjects and row["patient_id"] not in args.subjects:
            continue
        if row["fracture_side"].lower() not in ("left", "right"):
            raise ValueError(f"Invalid fracture side for {row['patient_id']}")
        case = dict(patient_id=row["patient_id"])
        for column, key in (("image_path", "image"), ("mask_path", "mask")):
            path = Path(row[column]); case[key] = str(path if path.is_absolute() else args.csv_file.resolve().parent/path)
        print(f"Registering {case['patient_id']}", flush=True)
        images, metadata = prepare(case, args)
        output = args.output_dir / case["patient_id"]
        results = {}
        for moving, fixed in (("right", "left"), ("left", "right")):
            name = f"{moving}_to_{fixed}"
            results[name] = register(*images[fixed], *images[moving], output / name, args)
        fracture = row["fracture_side"].lower()
        intact = "right" if fracture == "left" else "left"
        chosen = f"{intact}_to_{fracture}"
        metadata.update(fracture_side=fracture, intact_side=intact, intact_to_fractured_output=chosen,
                        arguments=vars(args), note="Separate reverse fit, not exact inverse. Right mirroring and centering excluded from deformation fields.")
        (output / "registration_metadata.json").write_text(json.dumps(metadata, default=str, indent=2))
        if not args.no_floor_visualization:
            from types import SimpleNamespace
            from visualize_floor_deformation import draw_subject
            draw_subject(row, SimpleNamespace(registration_dir=args.output_dir,
                         floor_dir=args.floor_dir, output_dir=output,
                         hu_min=args.hu_min, hu_max=args.hu_max,
                         jacobian_lower_thresholds=args.jacobian_lower_thresholds,
                         jacobian_upper_thresholds=args.jacobian_upper_thresholds))
        selected = results[chosen]
        summary.append(dict(patient_id=case["patient_id"], fracture_side=fracture,
                            intact_to_fractured_output=str(output / chosen), **selected))
        with (args.output_dir / "registration_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
        print(f"  Intact -> fractured Dice {selected['dice_before']:.3f} -> {selected['dice_after_deformation']:.3f}; "
              f"mean nonrigid pull displacement {selected['mean_nonrigid_mm']:.3f} mm", flush=True)
    page = ['<!doctype html><html><head><meta charset="utf-8"><title>Registration stages</title>',
            '<style>body{font-family:Arial;margin:24px}img{max-width:100%;height:auto}</style></head><body>',
            f'<h1>{args.rigid_source.upper()} rigid / {args.deformation_source.upper()} nonrigid registration</h1>',
            '<p>Fixed CT, initialized moving CT, rigidly aligned CT, nonrigidly aligned CT, and residual displacement. Subject-specific magnitude scales.</p>']
    for row in summary:
        name = html.escape(row['patient_id'])
        relative = (Path(row['intact_to_fractured_output'])/'registration_stages.png').relative_to(args.output_dir).as_posix()
        page.append(f'<h2>{name}</h2><a href="{relative}"><img loading="lazy" src="{relative}" alt="{name} registration stages"></a>')
        floor_relative = f"{row['patient_id']}/{row['patient_id']}_floor_magnitude_jacobian.png"
        if not args.no_floor_visualization and (args.output_dir/floor_relative).is_file():
            page.append(f'<h3>Orbital floor and deformation</h3><a href="{floor_relative}"><img loading="lazy" src="{floor_relative}" alt="{name} floor mask beside deformation"></a>')
            percentiles = f"{row['patient_id']}/{row['patient_id']}_magnitude_percentiles.png"
            page.append(f'<h3>Magnitude P50 / P75 / P95 / P97.5 / P99 / P99.9</h3><a href="{percentiles}"><img loading="lazy" src="{percentiles}" alt="{name} magnitude percentile thresholds"></a>')
            fixed_thresholds = f"{row['patient_id']}/{row['patient_id']}_magnitude_fixed_thresholds.png"
            page.append(f'<h3>Fixed magnitude thresholds: 3.5 / 4 / 4.5 / 5 mm</h3><a href="{fixed_thresholds}"><img loading="lazy" src="{fixed_thresholds}" alt="{name} fixed magnitude thresholds"></a>')
            jacobian_thresholds=f"{row['patient_id']}/{row['patient_id']}_jacobian_thresholds.png"
            page.append(f'<h3>Jacobian thresholds</h3><a href="{jacobian_thresholds}"><img loading="lazy" src="{jacobian_thresholds}" alt="{name} Jacobian thresholds"></a>')
    page.append('</body></html>')
    (args.output_dir/'index.html').write_text('\n'.join(page), encoding='utf-8')


if __name__ == "__main__":
    main()
