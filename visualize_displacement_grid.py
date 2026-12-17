"""Plot saved nonrigid pull grids over original fractured masks; no registration rerun."""
import argparse
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration-dir",type=Path,default=Path("checkpoints/orbital_registration_-1000_1000_hu_96"))
    parser.add_argument("--output-dir",type=Path,default=Path("checkpoints/original_mask_displacement_grid_images"))
    parser.add_argument("--grid-spacing-mm",type=float,default=5)
    parser.add_argument("--scale",type=float,default=1,help="Display multiplier; 1 preserves actual displacement")
    args=parser.parse_args()
    if args.grid_spacing_mm<=0 or args.scale<=0: parser.error("Spacing and scale must be positive")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    count=0
    for case in sorted(args.registration_dir.glob("*/registration_metadata.json")):
        meta=json.loads(case.read_text()); pid=case.parent.name
        folder=case.parent/meta["intact_to_fractured_output"]
        field=sitk.ReadImage(str(folder/"pull_field_nonrigid_mm.nii.gz"))
        mask=sitk.GetArrayFromImage(sitk.ReadImage(str(folder/"fixed_mask.nii.gz")))>0
        ct=sitk.GetArrayFromImage(sitk.ReadImage(str(folder/"fixed_ct.nii.gz")))
        u=sitk.GetArrayFromImage(field)
        # Physical LPS millimetres -> continuous image-index XYZ offsets.
        basis=np.array(field.GetDirection()).reshape(3,3)@np.diag(field.GetSpacing())
        offsets=np.einsum("ij,...j->...i",np.linalg.inv(basis),u)[...,::-1]
        center=np.round(np.argwhere(mask).mean(axis=0)).astype(int)
        for axis,plane in enumerate(["axial","coronal","sagittal"]):
            index=int(center[axis]); image=np.take(ct,index,axis=axis); outline=np.take(mask,index,axis=axis)
            remain=[d for d in range(3) if d!=axis]
            dy=np.take(offsets[...,remain[0]],index,axis=axis)*args.scale
            dx=np.take(offsets[...,remain[1]],index,axis=axis)*args.scale
            yy,xx=np.indices(image.shape,dtype=float)
            steps=[max(1,round(args.grid_spacing_mm/field.GetSpacing()[2-d])) for d in remain]
            fig,axes=plt.subplots(1,2,figsize=(11,5.5))
            for ax,deformed in zip(axes,[False,True]):
                ax.imshow(image,cmap="gray",vmin=-500,vmax=500,origin="lower")
                ax.contour(outline,levels=[.5],colors=["magenta"],linewidths=1.2)
                gx=xx+dx if deformed else xx; gy=yy+dy if deformed else yy
                for r in range(0,image.shape[0],steps[0]): ax.plot(gx[r,:],gy[r,:],color="cyan",lw=.65,alpha=.85)
                for c in range(0,image.shape[1],steps[1]): ax.plot(gx[:,c],gy[:,c],color="cyan",lw=.65,alpha=.85)
                ax.set(xlim=(0,image.shape[1]-1),ylim=(0,image.shape[0]-1),title="Nonrigid pull grid" if deformed else "Undeformed grid")
                ax.axis("off")
            fig.suptitle(f"{pid} | {plane} | original {meta['fracture_side']} fractured mask (magenta)")
            fig.text(.5,.025,f"Grid {args.grid_spacing_mm:g} mm; displacement x{args.scale:g}. Fixed-to-moving sampling grid; in-plane components only.",ha="center",fontsize=9)
            fig.tight_layout(rect=(0,.05,1,.94))
            fig.savefig(args.output_dir/f"{pid}_{plane}_nonrigid_grid.png",dpi=150)
            plt.close(fig);count+=1
    print(f"Saved {count} images to {args.output_dir.resolve()}")

if __name__=="__main__": main()
