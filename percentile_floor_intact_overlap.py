"""Compare whole-field magnitude percentile regions with floor and warped intact masks."""
import argparse
import csv
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from fracture_deformation_overlap import crop_label
from extract_registration_features import write_csv

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration-dir',type=Path,default=ROOT/'checkpoints/orbital_registration_-1000_1000_hu_96')
    p.add_argument('--floor-dir',type=Path,default=ROOT/'Dataset007_Orbit_iso_orbital_floor_mask')
    p.add_argument('--csv-file',type=Path,default=ROOT/'patient_level_data_with_orbital_volumes_dataset007.csv')
    p.add_argument('--output-dir',type=Path,default=ROOT/'checkpoints/percentile_floor_intact_overlap_-1000_1000_hu_96')
    p.add_argument('--percentiles',type=float,nargs='+',default=[95,97.5,99,99.9])
    a=p.parse_args()
    if any(not 0<=q<100 for q in a.percentiles):p.error('Percentiles must be in [0,100)')
    qs=sorted(set(a.percentiles));rows=[]
    cases=list(csv.DictReader(a.csv_file.open(newline='',encoding='utf-8-sig')))
    for c in cases:
        folder=a.registration_dir/c['patient_id'];meta=json.loads((folder/'registration_metadata.json').read_text())
        side=meta['fracture_side']
        if side!=c['fracture_side'].lower():raise ValueError('Side mismatch')
        d=folder/meta['intact_to_fractured_output']
        im=sitk.ReadImage(str(d/'nonrigid_magnitude_mm.nii.gz'));warped=sitk.ReadImage(str(d/'warped_mask.nii.gz'))
        if im.GetSize()!=warped.GetSize() or any(not np.allclose(getattr(im,k)(),getattr(warped,k)()) for k in ('GetOrigin','GetSpacing','GetDirection')):raise ValueError('Mask/field grid mismatch')
        m=sitk.GetArrayFromImage(im).transpose(2,1,0);intact=sitk.GetArrayFromImage(warped).transpose(2,1,0)>0
        if not np.isfinite(m).all():raise ValueError('Nonfinite magnitude')
        floor=nib.as_closest_canonical(nib.load(a.floor_dir/Path(c['image_path']).name))
        if not np.allclose(floor.affine,meta['canonical_source_affine'],atol=1e-4):raise ValueError('Floor grid mismatch')
        data=np.asarray(floor.dataobj)
        fracture,nf=crop_label(data,8 if side=='right' else 10,meta)
        remaining,nr=crop_label(data,7 if side=='right' else 9,meta)
        if fracture.shape!=m.shape:raise ValueError('Floor crop mismatch')
        v=float(abs(np.linalg.det(np.array(im.GetDirection()).reshape(3,3)@np.diag(im.GetSpacing()))))
        masks={'whole_floor':fracture|remaining,'fracture_floor':fracture,'remaining_floor':remaining,'intact_after_registration':intact,'floor_and_intact_after_registration':(fracture|remaining)&intact}
        previous=None
        for q in qs:
            cutoff=float(np.percentile(m,q));high=m>cutoff
            if previous is not None:assert not (high&~previous).any()
            previous=high
            r=dict(patient_id=c['patient_id'],fracture_side=side,enophthalmos=int(c['enophthalmos']),percentile=q,magnitude_cutoff_mm=cutoff,region_voxel_count=int(high.sum()),voxel_volume_mm3=v,floor_source_voxel_count=nf+nr)
            for name,mask in masks.items():
                n=int(mask.sum());overlap=int((mask&high).sum())
                r[name+'_voxel_count']=n
                r[name+'_overlap_voxels']=overlap
                r[name+'_overlap_volume_mm3']=overlap*v
                r[name+'_coverage_fraction']=overlap/n if n else None
                r[name+'_fraction_of_magnitude_region']=overlap/int(high.sum()) if high.any() else None
            rows.append(r)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(a.output_dir/'overlap_per_subject.csv',rows,list(rows[0]))
    summary=[]
    for q in qs:
        group=[r for r in rows if r['percentile']==q]
        r=dict(percentile=q,subjects=len(group),median_magnitude_cutoff_mm=float(np.median([x['magnitude_cutoff_mm'] for x in group])))
        for name in masks:
            counts=[x[name+'_overlap_voxels'] for x in group]
            r[name+'_median_overlap_voxels']=float(np.median(counts))
            r[name+'_total_overlap_voxels']=sum(counts)
            r[name+'_subjects_with_overlap']=sum(n>0 for n in counts)
            fractions=[x[name+'_coverage_fraction'] for x in group if x[name+'_coverage_fraction'] is not None]
            r[name+'_median_coverage_fraction']=float(np.median(fractions)) if fractions else None
        summary.append(r)
    write_csv(a.output_dir/'overlap_summary.csv',summary,list(summary[0]))
    (a.output_dir/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    (a.output_dir/'README.txt').write_text('Each subject has one row per percentile. Cutoffs computed independently on the entire saved nonrigid magnitude crop; strict magnitude > cutoff. No connected-component filtering.\nFloor means ipsilateral fractured-side floor: fracture label plus remaining floor label. Floor mapped with saved crop start and mirroring. Intact-after-registration means warped_mask in the intact-to-fractured direction, including rigid and nonrigid registration. Magnitude itself is residual nonrigid displacement.\nOverlap_voxels is intersection count; volume_mm3=count*voxel_volume. Coverage_fraction=intersection/mask voxels in crop; fraction_of_magnitude_region=intersection/threshold region voxels. floor_and_intact_after_registration reports the triple intersection. Fractions are 0-1. Summary medians are across subjects, not pooled percentages. These are exact threshold calculations, not interpolated values.\n')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(8,5));FigureCanvasAgg(fig);ax=fig.subplots()
    for name,label in [('whole_floor','Orbital floor'),('intact_after_registration','Intact orbit after registration')]:
        ax.plot(qs,[r[name+'_median_overlap_voxels'] for r in summary],marker='o',label=label)
    ax.set(xlabel='Whole-field magnitude percentile cutoff',ylabel='Median overlap voxel count across subjects')
    ax.set_xticks(qs);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(a.output_dir/'overlap_by_percentile.png',dpi=160)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
