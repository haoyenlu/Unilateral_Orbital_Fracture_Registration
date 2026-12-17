"""Locate floor-fracture labels within existing fixed-grid deformation fields.

python fracture_deformation_overlap.py
Label convention from the dataset coverage README: 8=right fracture, 10=left
fracture, 7=right remaining floor, 9=left remaining floor. Thresholds describe
displacement coverage, not validated clinical cutoffs. No registration is refit.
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

ROOT = Path(__file__).resolve().parent


def crop_label(data, value, metadata):
    side = metadata["fracture_side"]
    size = metadata["crop_size"]
    source = np.column_stack(np.where(data == value))
    local = source-np.array(metadata[side]["canonical_crop_start"])
    inside = np.all((local >= 0) & (local < size), axis=1)
    local = local[inside]
    if metadata[side]["mirrored"]:
        local[:, 0] = size-1-local[:, 0]
    result = np.zeros((size, size, size), dtype=np.uint8)
    if len(local):
        result[tuple(local.T)] = 1
    return result.astype(bool), len(source)


def subject(case, args):
    folder = args.registration_dir / case["patient_id"]
    metadata = json.loads((folder / "registration_metadata.json").read_text())
    if metadata["fracture_side"] != case["fracture_side"].lower():
        raise ValueError(f"Side mismatch: {case['patient_id']}")
    registration = folder / metadata["intact_to_fractured_output"]
    floor = nib.as_closest_canonical(nib.load(args.floor_dir / Path(case["image_path"]).name))
    if not np.allclose(floor.affine, metadata["canonical_source_affine"], atol=1e-4):
        raise ValueError(f"Source geometry mismatch: {case['patient_id']}")
    data = np.asarray(floor.dataobj)
    value = 8 if metadata["fracture_side"] == "right" else 10
    fracture, total = crop_label(data, value, metadata)
    remaining, _ = crop_label(data, 7 if value == 8 else 9, metadata)
    image = sitk.ReadImage(str(registration / "nonrigid_magnitude_mm.nii.gz"))
    mag = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(registration / "fixed_ct.nii.gz"))).transpose(2, 1, 0)
    orbit = sitk.GetArrayFromImage(sitk.ReadImage(str(registration / "fixed_mask.nii.gz"))).transpose(2, 1, 0) > 0
    if mag.shape != fracture.shape or not np.isfinite(mag).all():
        raise ValueError(f"Invalid field grid: {case['patient_id']}")
    destination = args.output_dir / case["patient_id"]
    destination.mkdir(parents=True, exist_ok=True)
    exported = sitk.GetImageFromArray(fracture.transpose(2, 1, 0).astype(np.uint8)); exported.CopyInformation(image)
    sitk.WriteImage(exported, str(destination / "fracture_mask_local.nii.gz"))
    count = int(fracture.sum())
    values = mag[fracture]
    row = dict(patient_id=case["patient_id"], fracture_side=metadata["fracture_side"], fracture_label=value,
               source_fracture_voxels=total, fracture_voxels_in_field=count,
               fracture_coverage_by_field=count/total if total else None,
               fracture_mean_mm=float(values.mean()) if count else None,
               fracture_p95_mm=float(np.percentile(values, 95)) if count else None,
               fracture_max_mm=float(values.max()) if count else None,
               fracture_fraction_outside_orbit=float((~orbit[fracture]).mean()) if count else None,
               remaining_floor_mean_mm=float(mag[remaining].mean()) if remaining.any() else None)
    for threshold in (0.5, 1.0, 2.0):
        row[f"fracture_fraction_above_{threshold:g}mm"] = float((values >= threshold).mean()) if count else None
    # Reconstructed HU ROI weight was saved by the outside-field visualization.
    weight_file = args.outside_dir / case["patient_id"] / "registration_roi_weight.nii.gz"
    if weight_file.is_file():
        weight = sitk.GetArrayFromImage(sitk.ReadImage(str(weight_file))).transpose(2, 1, 0)
        row["fracture_fraction_within_hu_roi"] = float((weight[fracture] > 0.05).mean()) if count else None
    else:
        row["fracture_fraction_within_hu_roi"] = None
    if count:
        figure = Figure(figsize=(12, 5)); FigureCanvasAgg(figure)
        axes = figure.subplots(1, 3)
        upper = max(float(np.percentile(mag[orbit | fracture], 99)), 0.1)
        for ax, (axis, name) in zip(axes, ((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
            other = tuple(i for i in range(3) if i != axis)
            index = int(fracture.sum(axis=other).argmax())
            c, m, f, o = [np.take(a, index, axis=axis).T for a in (ct, mag, fracture, orbit)]
            ax.imshow(c, origin="lower", cmap="gray", vmin=-200, vmax=300)
            heat = ax.imshow(np.ma.masked_where(m < 0.01, m), origin="lower", cmap="inferno", alpha=0.6, vmin=0, vmax=upper)
            if o.min() < 0.5 < o.max():
                ax.contour(o, levels=[0.5], colors=["lime"], linewidths=0.6)
            ax.contour(f, levels=[0.5], colors=["cyan"], linewidths=1.2)
            ax.set_title(f"{name}: slice {index}"); ax.set_xticks([]); ax.set_yticks([])
        color = figure.add_axes([0.94, 0.22, 0.012, 0.5]); figure.colorbar(heat, cax=color, label="Nonrigid pull magnitude (mm)")
        figure.suptitle(f"{case['patient_id']}: fracture label {value} (cyan), orbital mask (green)\n"
                       f"Fracture mean displacement {row['fracture_mean_mm']:.2f} mm; field coverage {row['fracture_coverage_by_field']:.0%}")
        figure.text(0.5, 0.03, "Each view selects the slice with most fracture voxels. Subject-specific color scale; not measured tissue motion.", ha="center", fontsize=9)
        figure.subplots_adjust(left=0.02, right=0.91, top=0.8, bottom=0.12, wspace=0.04)
        figure.savefig(destination / "fracture_deformation_overlap.png", dpi=150); figure.clear()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-file", type=Path, default=ROOT / "patient_level_data_with_orbital_volumes_dataset007.csv")
    parser.add_argument("--floor-dir", type=Path, default=ROOT / "Dataset007_Orbit_iso_orbital_floor_mask")
    parser.add_argument("--registration-dir", type=Path, default=ROOT / "checkpoints/orbital_registration_hu")
    parser.add_argument("--outside-dir", type=Path, default=ROOT / "checkpoints/outside_deformation_hu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/fracture_deformation_overlap_hu")
    args = parser.parse_args()
    with args.csv_file.open(newline="", encoding="utf-8-sig") as stream:
        cases = list(csv.DictReader(stream))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        rows.append(subject(case, args))
        print(f"{case['patient_id']}: fracture voxels {rows[-1]['fracture_voxels_in_field']}/{rows[-1]['source_fracture_voxels']}", flush=True)
    with (args.output_dir / "fracture_overlap.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    valid = [r for r in rows if r['fracture_mean_mm'] is not None]
    summary = dict(subjects=len(rows), subjects_with_fracture_label=len(valid),
                   full_fracture_field_coverage=sum(r['fracture_coverage_by_field'] == 1 for r in valid),
                   median_subject_fracture_mean_mm=float(np.median([r['fracture_mean_mm'] for r in valid])),
                   median_subject_fracture_fraction_above_1mm=float(np.median([r['fracture_fraction_above_1mm'] for r in valid])),
                   note="Coverage of finite dense field is not evidence of fracture-specific displacement. Thresholds 0.5/1/2mm are descriptive, not clinical cutoffs.")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    page = ['<!doctype html><html><head><meta charset="utf-8"><title>Fracture deformation overlap</title><style>body{font-family:Arial;margin:24px}img{max-width:100%}</style></head><body><h1>Fracture deformation overlap</h1><p>Cyan: fracture label. Green: orbital mask. Displacement shown on CT; color scales vary by subject.</p>']
    for row in valid:
        pid = html.escape(row['patient_id'])
        page.append(f'<h2>{pid}</h2><img loading="lazy" src="{pid}/fracture_deformation_overlap.png" alt="{pid}">')
    page.append('</body></html>')
    (args.output_dir / "index.html").write_text('\n'.join(page), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
