"""Export and visualize existing dense deformation outside each orbital mask.

python visualize_outside_deformation.py
Uses intact-to-fractured nonrigid PULL maps. The dense source field is unchanged.
Outside-only fields are visualization/analysis subsets, zeroed inside the mask;
the abrupt mask boundary makes them unsuitable as standalone warp transforms.
Outside the HU soft ROI, fields are weakly constrained smooth extensions.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from registration import hu_roi_weight

ROOT = Path(__file__).resolve().parent


def process(folder, output):
    metadata = json.loads((folder / "registration_metadata.json").read_text())
    d = folder / metadata["intact_to_fractured_output"]
    image = sitk.ReadImage(str(d / "fixed_ct.nii.gz"))
    mask_image = sitk.ReadImage(str(d / "fixed_mask.nii.gz"))
    field = sitk.ReadImage(str(d / "pull_field_nonrigid_mm.nii.gz"))
    for other in (mask_image, field):
        if (other.GetSize() != image.GetSize() or not np.allclose(other.GetOrigin(), image.GetOrigin())
                or not np.allclose(other.GetSpacing(), image.GetSpacing())
                or not np.allclose(other.GetDirection(), image.GetDirection())):
            raise ValueError(f"Grid mismatch for {folder.name}")
    vectors = sitk.GetArrayFromImage(field)
    mask = sitk.GetArrayFromImage(mask_image) > 0
    outside = ~mask
    magnitude = np.linalg.norm(vectors, axis=-1)
    if not np.isfinite(vectors).all():
        raise ValueError(f"Nonfinite field for {folder.name}")
    source = metadata["arguments"].get("deformation_source", "mask")
    weight = np.ones(mask.shape, dtype=np.float32)
    if source == "hu":
        moving_mask = sitk.ReadImage(str(d / "moving_mask.nii.gz"))
        rigid = sitk.ReadTransform(str(d / "rigid_pull_transform.tfm"))
        aligned_mask = sitk.Resample(moving_mask, mask_image, rigid, sitk.sitkNearestNeighbor, 0)
        weight = sitk.GetArrayFromImage(hu_roi_weight(mask_image, aligned_mask,
                                       metadata["arguments"].get("hu_roi_margin_mm", 5)))
    support = weight > 0.05
    subject_output = output / folder.name
    subject_output.mkdir(parents=True, exist_ok=True)
    for name, value, vector in (
        ("outside_nonrigid_pull_field_mm", vectors * outside[..., None], True),
        ("outside_nonrigid_magnitude_mm", magnitude * outside, False),
        ("outside_mask", outside.astype(np.uint8), False),
        ("registration_roi_weight", weight, False)):
        exported = sitk.GetImageFromArray(value, isVector=vector)
        exported.CopyInformation(image)
        sitk.WriteImage(exported, str(subject_output / f"{name}.nii.gz"))
    # Convert physical LPS vectors to index-axis components for displayed arrows.
    grid = np.array(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
    index_vectors = (vectors @ np.linalg.inv(grid).T).transpose(2, 1, 0, 3)
    ct = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
    mask, mag, support = [a.transpose(2, 1, 0) for a in (mask, magnitude, support)]
    centers = [int(np.rint(c.mean())) for c in np.where(mask)]
    upper = max(float(np.percentile(mag[support], 99)), 0.1)
    fig = Figure(figsize=(13, 11)); FigureCanvasAgg(fig)
    axes = fig.subplots(3, 3)
    for col, (axis, plane, components) in enumerate(((2, "Axial", (0, 1)), (1, "Coronal", (0, 2)), (0, "Sagittal", (1, 2)))):
        background, foreground, distance, supported = [np.take(a, centers[axis], axis=axis).T for a in (ct, mask, mag, support)]
        displacement = np.take(index_vectors, centers[axis], axis=axis).transpose(1, 0, 2)
        for row in range(3):
            ax = axes[row, col]
            ax.imshow(background, origin="lower", cmap="gray", vmin=-200, vmax=300)
            if row < 2:
                hidden = distance < 0.01
                if row == 1:
                    hidden = hidden | foreground
                heat = ax.imshow(np.ma.masked_where(hidden, distance), origin="lower", cmap="inferno", alpha=0.65, vmin=0, vmax=upper)
            else:
                yy, xx = np.mgrid[0:foreground.shape[0]:4, 0:foreground.shape[1]:4]
                choose = (~foreground[yy, xx]) & supported[yy, xx] & (distance[yy, xx] >= 0.01)
                ax.quiver(xx[choose], yy[choose], 3*displacement[yy, xx, components[0]][choose],
                          3*displacement[yy, xx, components[1]][choose], color="yellow",
                          angles="xy", scale_units="xy", scale=1, width=0.004)
            for contour, color in ((foreground, "lime"), (supported, "cyan")):
                if contour.min() < 0.5 < contour.max():
                    ax.contour(contour, levels=[0.5], colors=[color], linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(plane)
            if col == 0:
                ax.set_ylabel(["Full-crop deformation", "Outside orbital mask only", "Outside-mask pull vectors (3×)"][row])
    color_axis = fig.add_axes([0.94, 0.39, 0.012, 0.22])
    fig.colorbar(heat, cax=color_axis, label="Nonrigid pull magnitude (mm)")
    fig.suptitle(f"{folder.name}: {source.upper()} registration, intact {metadata['intact_side']} → fractured {metadata['fracture_side']}\n"
                 "Green: orbital mask. Cyan: HU ROI weight > 0.05 (when applicable).", fontsize=13)
    fig.text(0.5, 0.02, "Magnitude scale is subject-specific. Arrows: in-plane pull vectors, displayed at 3× actual length.\n"
             "Fields extend only over the saved crop. Beyond the HU ROI they are weakly constrained; not measured tissue motion.", ha="center", fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.91, top=0.89, bottom=0.08, wspace=0.04, hspace=0.1)
    path = subject_output / "outside_deformation_ct.png"
    fig.savefig(path, dpi=140); fig.clear()
    external = outside & (weight > 0.05)
    stats = dict(patient_id=folder.name, source=source, outside_voxels=int(outside.sum()),
                 outside_mean_mm=float(magnitude[outside].mean()), outside_max_mm=float(magnitude[outside].max()),
                 outside_supported_voxels=int(external.sum()),
                 outside_supported_mean_mm=float(magnitude[external].mean()) if external.any() else None,
                 note="Masked subsets are not warp transforms. Pull vectors are defined on fixed local coordinates; weak support outside ROI.")
    (subject_output / "outside_metrics.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration-dir", type=Path, default=ROOT / "checkpoints/orbital_registration_hu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/outside_deformation_hu")
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.registration_dir.glob("*/registration_metadata.json"))
    if not folders:
        raise ValueError("No registration metadata found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in folders:
        rows.append(process(folder, args.output_dir))
        print(f"Exported outside field: {folder.name} ({len(rows)}/{len(folders)})", flush=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(rows, indent=2))
    page = ['<!doctype html><html><head><meta charset="utf-8"><title>Outside orbital deformation</title>',
            '<style>body{font-family:Arial;margin:24px;background:#eee}section{background:white;padding:12px;margin:16px 0}img{max-width:100%;height:auto}</style></head><body>',
            '<h1>Deformation outside the orbital mask</h1><p>Full field, outside-only field, and outside pull vectors on CT. Subject-specific scales; arrows magnified 3×. Outside the intensity ROI, deformation is weakly constrained.</p>']
    for row in rows:
        pid = html.escape(row['patient_id'])
        page.append(f'<section><h2>{pid}</h2><a href="{pid}/outside_deformation_ct.png"><img loading="lazy" src="{pid}/outside_deformation_ct.png" alt="{pid} outside deformation"></a></section>')
    page.append('</body></html>')
    (args.output_dir / "index.html").write_text('\n'.join(page), encoding="utf-8")


if __name__ == "__main__":
    main()
