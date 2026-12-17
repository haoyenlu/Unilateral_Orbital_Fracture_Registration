"""Side-by-side orbital floor labels and HU-driven deformation, all subjects.

python visualize_floor_deformation.py
Jacobian panels can be configured with --jacobian-lower-thresholds and
--jacobian-upper-thresholds (inclusive <= and >= selections, respectively).
Rows: axial, coronal, sagittal. Left: remaining floor and fracture mask on CT.
Middle: nonrigid pull magnitude. Right: nonrigid pull Jacobian determinant.
Floor labels are transformed with the saved crop and right-mirroring metadata,
not registered again. The gallery contains only index.html and subject PNGs.
"""
import argparse
import csv
import html
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

from fracture_deformation_overlap import crop_label

ROOT = Path(__file__).resolve().parent


def plot_magnitude_percentiles(patient, ct, magnitude, fracture, remaining, orbit, output, hu_min, hu_max):
    """Whole-field quantile exceedance maps; same population as whole_field features."""
    percentiles = (50, 75, 95, 97.5, 99, 99.9)
    thresholds = np.percentile(magnitude, percentiles)
    upper = max(float(magnitude.max()), 0.01)
    figure = Figure(figsize=(28, 14)); FigureCanvasAgg(figure)
    axes = figure.subplots(3, len(percentiles))
    for row, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        index = int(fracture.sum(axis=tuple(i for i in range(3) if i != axis)).argmax())
        c, m, f, r, o = [np.take(a, index, axis=axis).T for a in (ct, magnitude, fracture, remaining, orbit)]
        for col, (percentile, threshold) in enumerate(zip(percentiles, thresholds)):
            ax = axes[row, col]
            ax.imshow(c, origin="lower", cmap="gray", vmin=hu_min, vmax=hu_max)
            heat = ax.imshow(np.ma.masked_where(m < threshold, m), origin="lower", cmap="inferno",
                             vmin=0, vmax=upper, alpha=0.7)
            for mask, color in ((o, "lime"), (r, "gold"), (f, "cyan")):
                if mask.min() < 0.5 < mask.max():
                    ax.contour(mask, levels=[0.5], colors=[color], linewidths=0.7)
            ax.set_title(f"{plane}: magnitude ≥ P{percentile}\nthreshold = {threshold:.4f} mm")
            ax.set_xticks([]); ax.set_yticks([])
    color = figure.add_axes([0.93, 0.22, 0.012, 0.52])
    figure.colorbar(heat, cax=color, label="Nonrigid pull magnitude (mm)")
    figure.suptitle(f"{patient}: whole-field magnitude percentile exceedance maps\n"
                   "Columns retain magnitude ≥ P50, P75, P95, P97.5, P99, P99.9; identical slices and color scale.", fontsize=13)
    fractions = [(magnitude >= t).mean() for t in thresholds]
    figure.text(0.5, 0.03, "Percentiles use every saved crop voxel, including background; ties can retain more than the nominal fraction.\n"
                + "Retained whole-field fractions: " + "; ".join(f"P{p}: {v:.1%}" for p, v in zip(percentiles, fractions))
                + ". Floor outlines do not restrict percentile calculation.", ha="center", fontsize=9)
    figure.subplots_adjust(left=0.02, right=0.9, top=0.9, bottom=0.1, hspace=0.16, wspace=0.04)
    path = output/f"{patient}_magnitude_percentiles.png"
    figure.savefig(path, dpi=140); figure.clear()
    return path.name


def draw_subject(case, args):
    patient = case["patient_id"]
    source = args.registration_dir / patient
    metadata = json.loads((source / "registration_metadata.json").read_text())
    if metadata["fracture_side"] != case["fracture_side"].lower():
        raise ValueError(f"Fracture side mismatch: {patient}")
    registration = source / metadata["intact_to_fractured_output"]
    floor_image = nib.as_closest_canonical(nib.load(args.floor_dir / Path(case["image_path"]).name))
    if not np.allclose(floor_image.affine, metadata["canonical_source_affine"], atol=1e-4):
        raise ValueError(f"Floor/source grid mismatch: {patient}")
    floor = np.asarray(floor_image.dataobj)
    fracture_label, remaining_label = (8, 7) if metadata["fracture_side"] == "right" else (10, 9)
    fracture, fracture_total = crop_label(floor, fracture_label, metadata)
    remaining, remaining_total = crop_label(floor, remaining_label, metadata)
    if not fracture.any():
        raise ValueError(f"No fracture label for {patient}")
    arrays = {}
    for key in ("fixed_ct", "fixed_mask", "nonrigid_magnitude_mm", "nonrigid_pull_jacobian"):
        arrays[key] = sitk.GetArrayFromImage(sitk.ReadImage(str(registration / f"{key}.nii.gz"))).transpose(2, 1, 0)
        if arrays[key].shape != fracture.shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid CT/field shape or values: {patient}")
    mag = arrays["nonrigid_magnitude_mm"]
    orbit = arrays["fixed_mask"] > 0
    upper = max(float(np.percentile(mag[orbit | fracture | remaining], 99)), 0.1)
    figure = Figure(figsize=(16, 14)); FigureCanvasAgg(figure)
    axes = figure.subplots(3, 3)
    hu_min, hu_max = getattr(args, "hu_min", -200), getattr(args, "hu_max", 300)
    for row, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        index = int(fracture.sum(axis=tuple(i for i in range(3) if i != axis)).argmax())
        ct, disp, jac, frac, rest, orb = [np.take(a, index, axis=axis).T for a in
                                   (arrays["fixed_ct"], mag, arrays["nonrigid_pull_jacobian"], fracture, remaining, orbit)]
        for col in range(3):
            ax = axes[row, col]
            ax.imshow(ct, origin="lower", cmap="gray", vmin=hu_min, vmax=hu_max)
            if col == 0:
                labels = np.zeros(frac.shape, dtype=np.uint8)
                labels[rest] = 1; labels[frac] = 2
                ax.imshow(np.ma.masked_where(labels == 0, labels), origin="lower",
                          cmap=ListedColormap(["none", "gold", "cyan"]), vmin=0, vmax=2, alpha=0.85,
                          interpolation="nearest")
            else:
                if col == 1:
                    heat = ax.imshow(np.ma.masked_where(disp < 0.01, disp), origin="lower", cmap="inferno",
                                     alpha=0.65, vmin=0, vmax=upper)
                else:
                    jac_heat = ax.imshow(jac, origin="lower", cmap="coolwarm", alpha=0.65,
                                        norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=2))
                    ax.imshow(np.ma.masked_where(jac > 0, np.ones_like(jac)), origin="lower",
                              cmap=ListedColormap(["magenta"]), alpha=0.9, vmin=0, vmax=1)
                for label, color in ((rest, "gold"), (frac, "cyan")):
                    if label.min() < 0.5 < label.max():
                        ax.contour(label, levels=[0.5], colors=[color], linewidths=0.9)
            if orb.min() < 0.5 < orb.max():
                ax.contour(orb, levels=[0.5], colors=["lime"], linewidths=0.6)
            ax.set_title(f"{plane}, slice {index}: {['floor labels', 'magnitude', 'pull Jacobian'][col]}")
            ax.set_xticks([]); ax.set_yticks([])
    color_axis = figure.add_axes([0.92, 0.56, 0.012, 0.24])
    figure.colorbar(heat, cax=color_axis, label="Nonrigid pull displacement magnitude (mm)")
    jac_axis = figure.add_axes([0.92, 0.23, 0.012, 0.24])
    figure.colorbar(jac_heat, cax=jac_axis, label="Pull Jacobian determinant (unitless)", extend="both")
    figure.suptitle(f"{patient}: {metadata['fracture_side']} orbital floor beside deformation\n"
                   "Floor mask | displacement magnitude | pull Jacobian: same slice and CT window.", fontsize=13)
    figure.legend(handles=[Patch(color="gold", label=f"Remaining ipsilateral floor (label {remaining_label})"),
                           Patch(color="cyan", label=f"Fracture (label {fracture_label})"),
                           Patch(color="lime", label="Orbital mask outline")],
                  loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=1, fontsize=10)
    figure.text(0.5, 0.015, f"Magnitude scale varies by subject. Jacobian scale: 0–2, centered at 1; magenta = J≤0 (folding). CT: {hu_min:g} to {hu_max:g} HU.\n"
                "J describes the fixed-to-moving pull map, not forward tissue volume change; values outside 0–2 saturate.",
                ha="center", fontsize=9)
    figure.subplots_adjust(left=0.03, right=0.9, top=0.92, bottom=0.12, wspace=0.06, hspace=0.13)
    path = args.output_dir / f"{patient}_floor_magnitude_jacobian.png"
    figure.savefig(path, dpi=140); figure.clear()
    percentile_image = plot_magnitude_percentiles(patient, arrays["fixed_ct"], mag, fracture, remaining, orbit,
                                                 args.output_dir, hu_min, hu_max)
    fixed_threshold_image = plot_fixed_magnitude_thresholds(patient, arrays["fixed_ct"], mag, fracture, remaining, orbit,
                                                          args.output_dir, hu_min, hu_max)
    jacobian_threshold_image = plot_jacobian_thresholds(patient, arrays["fixed_ct"], arrays["nonrigid_pull_jacobian"],
        fracture, remaining, orbit, args.output_dir, hu_min, hu_max,
        getattr(args, "jacobian_lower_thresholds", [0.5, 0.8, 0.9]),
        getattr(args, "jacobian_upper_thresholds", [1.1, 1.2, 1.5]))
    return dict(patient_id=patient, image=path.name, fracture_voxels=int(fracture.sum()),
                fracture_total=fracture_total, remaining_voxels=int(remaining.sum()), remaining_total=remaining_total,
                percentile_image=percentile_image, fixed_threshold_image=fixed_threshold_image,
                jacobian_threshold_image=jacobian_threshold_image)


def plot_fixed_magnitude_thresholds(patient, ct, magnitude, fracture, remaining, orbit, output, hu_min, hu_max):
    """Fixed, inclusive thresholds, independent of subject-specific percentiles."""
    thresholds = (3.5, 4.0, 4.5, 5.0)
    upper = max(float(magnitude.max()), 5.0)
    figure = Figure(figsize=(20, 14)); FigureCanvasAgg(figure)
    axes = figure.subplots(3, len(thresholds))
    peak = np.unravel_index(np.argmax(magnitude), magnitude.shape)
    for row, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        index = peak[axis]
        c, m, f, r, o = [np.take(a, index, axis=axis).T for a in (ct, magnitude, fracture, remaining, orbit)]
        for col, threshold in enumerate(thresholds):
            ax = axes[row, col]
            ax.imshow(c, origin="lower", cmap="gray", vmin=hu_min, vmax=hu_max)
            heat = ax.imshow(np.ma.masked_where(m < threshold, m), origin="lower", cmap="inferno",
                             vmin=0, vmax=upper, alpha=0.7)
            for mask, color in ((o, "lime"), (r, "gold"), (f, "cyan")):
                if mask.min() < 0.5 < mask.max():
                    ax.contour(mask, levels=[0.5], colors=[color], linewidths=0.7)
            ax.set_title(f"{plane}, slice {index}: magnitude ≥ {threshold:g} mm")
            ax.set_xticks([]); ax.set_yticks([])
    color = figure.add_axes([0.93, 0.22, 0.012, 0.52])
    figure.colorbar(heat, cax=color, label="Nonrigid pull magnitude (mm)")
    figure.suptitle(f"{patient}: fixed magnitude thresholds, identical slices and color scale", fontsize=13)
    counts = [int((magnitude >= threshold).sum()) for threshold in thresholds]
    figure.text(0.5, 0.03, "Whole-field retained voxel counts: " + "; ".join(f"≥{t:g} mm: {n:,}" for t, n in zip(thresholds, counts))
                + ".\nSlices pass through the whole-field maximum. No colored voxels means that threshold is not reached. Floor masks do not restrict thresholding.",
                ha="center", fontsize=9)
    figure.subplots_adjust(left=0.02, right=0.9, top=0.92, bottom=0.1, hspace=0.14, wspace=0.04)
    path = output/f"{patient}_magnitude_fixed_thresholds.png"
    figure.savefig(path, dpi=140); figure.clear()
    return path.name


def plot_jacobian_thresholds(patient, ct, jacobian, fracture, remaining, orbit, output, hu_min, hu_max, lower, upper):
    """Inclusive whole-crop pull-Jacobian thresholds, on matched CT slices."""
    thresholds = [("le", float(t)) for t in sorted(set(lower))]+[("ge", float(t)) for t in sorted(set(upper))]
    if not thresholds or any(not np.isfinite(t) or t < 0 for _, t in thresholds):
        raise ValueError("Need finite nonnegative Jacobian thresholds")
    figure = Figure(figsize=(max(12, 4*len(thresholds)), 14)); FigureCanvasAgg(figure)
    axes = figure.subplots(3, len(thresholds), squeeze=False)
    counts = []
    for operator, threshold in thresholds:
        selected = jacobian <= threshold if operator == "le" else jacobian >= threshold
        counts.append(int(selected.sum()))
    for row, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        index = int(fracture.sum(axis=tuple(i for i in range(3) if i != axis)).argmax())
        c, j, f, r, o = [np.take(a, index, axis=axis).T for a in (ct, jacobian, fracture, remaining, orbit)]
        for col, (operator, threshold) in enumerate(thresholds):
            selected = j <= threshold if operator == "le" else j >= threshold
            symbol = "≤" if operator == "le" else "≥"
            ax = axes[row,col]
            ax.imshow(c, origin="lower", cmap="gray", vmin=hu_min, vmax=hu_max)
            heat = ax.imshow(np.ma.masked_where(~selected, j), origin="lower", cmap="coolwarm",
                             norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=2), alpha=0.7)
            folds = selected & (j <= 0)
            ax.imshow(np.ma.masked_where(~folds, np.ones_like(j)), origin="lower", cmap=ListedColormap(["magenta"]),
                      alpha=0.9, vmin=0, vmax=1)
            for mask,color in ((o,"lime"),(r,"gold"),(f,"cyan")):
                if mask.min() < 0.5 < mask.max():
                    ax.contour(mask,levels=[0.5],colors=[color],linewidths=0.7)
            ax.set_title(f"{plane}, slice {index}: J {symbol} {threshold:g}")
            ax.set_xticks([]);ax.set_yticks([])
    color=figure.add_axes([0.93,0.22,0.012,0.52])
    figure.colorbar(heat,cax=color,label="Pull Jacobian determinant (unitless)",extend="both")
    figure.suptitle(f"{patient}: Jacobian threshold overlays (whole-field selection)\n"
                   "Blue: J<1; red: J>1; magenta: J≤0. Floor contours do not restrict thresholding.",fontsize=13)
    count_text="; ".join(f"J {'≤' if op=='le' else '≥'} {t:g}: {n:,}" for (op,t),n in zip(thresholds,counts))
    figure.text(0.5,0.03,"Whole-field voxel counts: "+count_text+".\n"
        "Matched slices maximize fracture area; selected voxels may occur on other slices. Scale 0–2, centered at 1; extremes saturate.\n"
        "These are fixed-to-moving pull maps, not forward tissue volume changes. Fields outside the HU ROI are weakly constrained.",ha="center",fontsize=9)
    figure.subplots_adjust(left=0.02,right=0.9,top=0.9,bottom=0.11,hspace=0.15,wspace=0.04)
    path=output/f"{patient}_jacobian_thresholds.png"
    figure.savefig(path,dpi=140);figure.clear()
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-file", type=Path, default=ROOT / "patient_level_data_with_orbital_volumes_dataset007.csv")
    parser.add_argument("--floor-dir", type=Path, default=ROOT / "Dataset007_Orbit_iso_orbital_floor_mask")
    parser.add_argument("--registration-dir", type=Path, default=ROOT / "checkpoints/orbital_registration_hu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "floor_deformation_jacobian_gallery")
    parser.add_argument("--jacobian-lower-thresholds",type=float,nargs="+",default=[0.5,0.8,0.9],help="Visualization: retain J <= each threshold")
    parser.add_argument("--jacobian-upper-thresholds",type=float,nargs="+",default=[1.1,1.2,1.5],help="Visualization: retain J >= each threshold")
    args = parser.parse_args()
    if any(not np.isfinite(t) or t<0 for t in args.jacobian_lower_thresholds+args.jacobian_upper_thresholds):
        parser.error("Jacobian thresholds must be finite and nonnegative")
    with args.csv_file.open(newline="", encoding="utf-8-sig") as stream:
        cases = list(csv.DictReader(stream))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        rows.append(draw_subject(case, args))
        print(f"Visualized {case['patient_id']} ({len(rows)}/{len(cases)}); "
              f"fracture coverage {rows[-1]['fracture_voxels']}/{rows[-1]['fracture_total']}, "
              f"remaining floor {rows[-1]['remaining_voxels']}/{rows[-1]['remaining_total']}", flush=True)
    page = ['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
            '<title>Orbital floor and deformation</title><style>body{font-family:Arial;margin:24px;background:#eee}section{background:white;padding:16px;margin:20px 0}img{max-width:100%;height:auto}nav a{display:inline-block;margin:4px 10px 4px 0}</style></head><body>',
            '<h1>Orbital floor, displacement magnitude and Jacobian</h1><p>Columns: floor labels, displacement magnitude, pull Jacobian determinant. Gold: remaining floor. Cyan: fracture. Green: orbital outline. Jacobian colors are centered at 1 (blue below 1, red above 1); magenta marks nonpositive values. Pull-map Jacobians are not forward tissue volume changes.</p>',
            '<nav>'+''.join(f'<a href="#{html.escape(r["patient_id"])}">{html.escape(r["patient_id"])}</a>' for r in rows)+'</nav>']
    for row in rows:
        pid = html.escape(row['patient_id'])
        page.append(f'<section id="{pid}"><h2>{pid}</h2><a href="{row["image"]}"><img loading="lazy" src="{row["image"]}" alt="{pid} floor labels and deformation"></a></section>')
        page.append(f'<section><h3>{pid}: magnitude P50 / P75 / P95 / P97.5 / P99 / P99.9</h3><a href="{row["percentile_image"]}"><img loading="lazy" src="{row["percentile_image"]}" alt="{pid} whole-field magnitude percentile thresholds"></a></section>')
        page.append(f'<section><h3>{pid}: fixed magnitude thresholds 3.5 / 4 / 4.5 / 5 mm</h3><a href="{row["fixed_threshold_image"]}"><img loading="lazy" src="{row["fixed_threshold_image"]}" alt="{pid} fixed magnitude thresholds"></a></section>')
        page.append(f'<section><h3>{pid}: Jacobian thresholds</h3><a href="{row["jacobian_threshold_image"]}"><img loading="lazy" src="{row["jacobian_threshold_image"]}" alt="{pid} Jacobian above and below thresholds"></a></section>')
    page.append('</body></html>')
    (args.output_dir / "index.html").write_text('\n'.join(page), encoding="utf-8")
    print(f"Saved {len(rows)} floor/magnitude/Jacobian panels, {len(rows)} percentile panels, {len(rows)} fixed-magnitude panels, {len(rows)} Jacobian-threshold panels and index.html to {args.output_dir}")


if __name__ == "__main__":
    main()
