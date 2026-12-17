"""Overlay intact-to-fractured registration deformation on CT for every subject.

python visualize_deformation_ct.py
Consumes existing registration outputs, without fitting another registration.
All images use the fixed fractured orbit's local coordinate frame. Moving CT
is the mirrored/centered intact orbit; warped CT uses the saved full transform.
Heatmaps show the NONRIGID PULL displacement magnitude in mm on the fixed CT.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT = Path(__file__).resolve().parent


def load_array(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).transpose(2, 1, 0)


def visualize_subject(folder, output):
    metadata = json.loads((folder / "registration_metadata.json").read_text())
    source = metadata.get("arguments", {}).get("deformation_source", "mask")
    registration = folder / metadata["intact_to_fractured_output"]
    arrays = {name: load_array(registration / f"{name}.nii.gz")
              for name in ("fixed_ct", "fixed_mask", "moving_ct", "warped_ct", "warped_mask", "nonrigid_magnitude_mm")}
    shape = arrays["fixed_ct"].shape
    if any(a.shape != shape for a in arrays.values()):
        raise ValueError(f"Mismatched arrays for {folder.name}")
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError(f"Non-finite images for {folder.name}")
    positions = np.where(arrays["fixed_mask"] > 0)
    centers = [int(np.rint(p.mean())) for p in positions]
    mag = arrays["nonrigid_magnitude_mm"]
    # One scale shared across all three views within this subject.
    upper = max(float(np.percentile(mag[arrays["fixed_mask"] > 0], 99)), 0.1)
    fig = Figure(figsize=(13, 13)); FigureCanvasAgg(fig)
    axes = fig.subplots(4, 3)
    for col, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        slices = {key: np.take(value, centers[axis], axis=axis).T for key, value in arrays.items()}
        for row, key in enumerate(("fixed_ct", "moving_ct", "warped_ct", "fixed_ct")):
            ax = axes[row, col]
            ax.imshow(slices[key], origin="lower", cmap="gray", vmin=-200, vmax=300)
            if row in (0, 2, 3):
                masks = [(slices["fixed_mask"], "lime")]
                if row == 2:
                    masks.append((slices["warped_mask"], "cyan"))
                for mask, color in masks:
                    if mask.min() < 0.5 < mask.max():
                        ax.contour(mask, levels=[0.5], colors=[color], linewidths=0.7)
            if row == 3:
                # Restrict heatmap to fractured-mask ROI; keep CT visible underneath.
                overlay = np.ma.masked_where(slices["fixed_mask"] == 0, slices["nonrigid_magnitude_mm"])
                heat = ax.imshow(overlay, origin="lower", cmap="inferno", alpha=0.65, vmin=0, vmax=upper)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{plane}: slice {centers[axis]}")
            if col == 0:
                ax.set_ylabel(["Fractured CT (target)", "Intact CT before warp", "Intact CT after warp",
                               "Deformation on fractured CT"][row], fontsize=11)
    color_axis = fig.add_axes([0.935, 0.09, 0.012, 0.14])
    fig.colorbar(heat, cax=color_axis, label="Nonrigid pull displacement (mm)")
    fig.suptitle(f"{folder.name}: intact {metadata['intact_side']} → fractured {metadata['fracture_side']}\n"
                 f"{source.upper()}-driven deformation. Green: target mask; cyan: warped intact mask.", fontsize=14)
    fig.text(0.5, 0.02, "CT window: −200 to 300 HU. Heatmap scale is subject-specific; values above the 99th percentile saturate.\n"
             "Pull-field magnitude describes registration shape correspondence, not measured tissue motion.", ha="center", fontsize=9)
    fig.subplots_adjust(left=0.09, right=0.92, top=0.91, bottom=0.07, hspace=0.12, wspace=0.05)
    path = output / f"{folder.name}_ct_deformation.png"
    fig.savefig(path, dpi=140)
    fig.clear()
    return dict(patient_id=folder.name, image=path.name,
                deformation_source=source,
                intact_side=metadata["intact_side"], fracture_side=metadata["fracture_side"],
                scale_max_mm=upper, slices_xyz=centers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration-dir", type=Path, default=ROOT / "checkpoints/deformation_registration")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/deformation_ct_visualizations")
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.registration_dir.glob("*/registration_metadata.json"))
    if not folders:
        raise ValueError("No registrations found; run registration.py first")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in folders:
        rows.append(visualize_subject(folder, args.output_dir))
        print(f"Visualized {folder.name} ({len(rows)}/{len(folders)})", flush=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(rows, indent=2))
    gallery = ['<!doctype html><html><head><meta charset="utf-8"><title>Orbital deformation on CT</title>',
               '<style>body{font-family:Arial;margin:24px;background:#eee}section{background:white;padding:16px;margin:20px 0}img{max-width:100%;height:auto}a{margin-right:12px}</style></head><body>',
               '<h1>Orbital deformation on CT</h1><p>Each subject: fractured CT, intact CT before and after warp, and deformation overlay. Heatmap scales differ between subjects.</p>',
               '<nav>'+''.join(f'<a href="#{html.escape(r["patient_id"])}">{html.escape(r["patient_id"])}</a>' for r in rows)+'</nav>']
    for row in rows:
        pid = html.escape(row["patient_id"])
        gallery.append(f'<section id="{pid}"><h2>{pid}</h2><a href="{row["image"]}"><img loading="lazy" src="{row["image"]}" alt="{pid} deformation CT views"></a></section>')
    gallery.append('</body></html>')
    (args.output_dir / "index.html").write_text('\n'.join(gallery), encoding="utf-8")
    print(f"Saved {len(rows)} subject visualizations and index.html to {args.output_dir}")


if __name__ == "__main__":
    main()
