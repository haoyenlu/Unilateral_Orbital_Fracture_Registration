"""Extract displacement magnitude within Jacobian-defined expansion/compression regions."""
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
    p.add_argument('--output-dir',type=Path,default=ROOT/'checkpoints/magnitude_in_jacobian_regions_-1000_1000_hu_96')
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
        im=sitk.ReadImage(str(d/'nonrigid_pull_jacobian.nii.gz'));warped=sitk.ReadImage(str(d/'warped_mask.nii.gz'))
        if im.GetSize()!=warped.GetSize() or any(not np.allclose(getattr(im,k)(),getattr(warped,k)()) for k in ('GetOrigin','GetSpacing','GetDirection')):raise ValueError('Mask/field grid mismatch')
        m=sitk.GetArrayFromImage(im).transpose(2,1,0);intact=sitk.GetArrayFromImage(warped).transpose(2,1,0)>0
        if not np.isfinite(m).all():raise ValueError('Nonfinite Jacobian')
        mag_image=sitk.ReadImage(str(d/'nonrigid_magnitude_mm.nii.gz'))
        if im.GetSize()!=mag_image.GetSize() or any(not np.allclose(getattr(im,k)(),getattr(mag_image,k)()) for k in ('GetOrigin','GetSpacing','GetDirection')):raise ValueError('Magnitude/Jacobian grid mismatch')
        magnitude=sitk.GetArrayFromImage(mag_image).transpose(2,1,0)
        if not np.isfinite(magnitude).all() or (magnitude<0).any():raise ValueError('Invalid magnitude')

        floor=nib.as_closest_canonical(nib.load(a.floor_dir/Path(c['image_path']).name))
        if not np.allclose(floor.affine,meta['canonical_source_affine'],atol=1e-4):raise ValueError('Floor grid mismatch')
        data=np.asarray(floor.dataobj)
        fracture,nf=crop_label(data,8 if side=='right' else 10,meta)
        remaining,nr=crop_label(data,7 if side=='right' else 9,meta)
        if fracture.shape!=m.shape:raise ValueError('Floor crop mismatch')
        v=float(abs(np.linalg.det(np.array(im.GetDirection()).reshape(3,3)@np.diag(im.GetSpacing()))))
        masks={'whole_floor':fracture|remaining,'fracture_floor':fracture,'remaining_floor':remaining,'intact_after_registration':intact,'floor_and_intact_after_registration':(fracture|remaining)&intact}
        for kind,base in [('expansion',m>1),('compression',(m>0)&(m<1))]:
            previous=None
            for q in qs:
                cutoff_percentile=q if kind=='expansion' else 100-q
                cutoff=float(np.percentile(m[base],cutoff_percentile)) if base.any() else None
                high=base & ((m>cutoff) if kind=='expansion' else (m<cutoff)) if cutoff is not None else np.zeros_like(base)
                if previous is not None:assert not (high&~previous).any()
                previous=high
                r=dict(patient_id=c['patient_id'],fracture_side=side,enophthalmos=int(c['enophthalmos']),region_type=kind,tail_percentile=q,jacobian_cutoff_percentile=cutoff_percentile,jacobian_cutoff=cutoff,eligible_voxel_count=int(base.sum()),nonpositive_jacobian_voxel_count=int((m<=0).sum()),region_voxel_count=int(high.sum()),region_volume_mm3=int(high.sum())*v,voxel_volume_mm3=v,floor_source_voxel_count=nf+nr,
                       integrated_jacobian_change_mm3=float(np.abs(m[high].astype(np.float64)-1).sum()*v))
                for name,mask in masks.items():
                    n=int(mask.sum());overlap=int((mask&high).sum())
                    r[name+'_voxel_count']=n
                    r[name+'_overlap_voxels']=overlap
                    r[name+'_overlap_volume_mm3']=overlap*v
                    r[name+'_coverage_fraction']=overlap/n if n else None
                    r[name+'_fraction_of_selected_region']=overlap/int(high.sum()) if high.any() else None
                scopes={'jacobian_region':high, **{name:high&mask for name,mask in masks.items()}}
                for scope,region in scopes.items():
                    values=magnitude[region].astype(np.float64)
                    r[scope+'_magnitude_voxel_count']=len(values)
                    for stat in ('mean','std','min','max'):
                        r[scope+'_magnitude_'+stat+'_mm']=float(getattr(values,stat)()) if len(values) else None
                    for percentile in (50,75,95,97.5,99,99.9):
                        key=str(percentile).replace('.','p')
                        r[scope+'_magnitude_p'+key+'_mm']=float(np.percentile(values,percentile)) if len(values) else None
                rows.append(r)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(a.output_dir/'magnitude_features.csv',rows,list(rows[0]))
    definitions={k:k.replace('_',' ')+'. See README for region definitions.' for k in rows[0]}
    for k in definitions:
        if '_magnitude_' in k:
            scope,stat=k.split('_magnitude_',1)
            definitions[k]=f'Displacement magnitude {stat} within selected Jacobian region intersected with {scope}; mm for statistics, voxel count for counts. Blank statistic if region empty. p50 is median; std uses population denominator.'
    write_csv(a.output_dir/'magnitude_features_with_descriptions.csv',[definitions,*rows],list(rows[0]))
    write_csv(a.output_dir/'feature_descriptions.csv',[dict(feature=k,description=definitions[k]) for k in definitions],['feature','description'])
    summary=[]
    for kind in ('expansion','compression'):
        for q in qs:
            group=[r for r in rows if r['region_type']==kind and r['tail_percentile']==q]
            r=dict(region_type=kind,tail_percentile=q,subjects=len(group))
            for key in rows[0]:
                if '_magnitude_' in key:
                    values=[x[key] for x in group if x[key] is not None]
                    r['median_'+key]=float(np.median(values)) if values else None
                    if key.endswith('_p95_mm'):r[key+'_valid_subjects']=len(values)
            summary.append(r)
    write_csv(a.output_dir/'summary.csv',summary,list(summary[0]))
    (a.output_dir/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    (a.output_dir/'README.txt').write_text(
        '33 subjects, two region types, four percentile cutoffs by default. Each row is one subject/type/cutoff.\n'
        'For severity q: expansion region J>Pq(J|J>1); compression region 0<J<P(100-q)(J|0<J<1). Cutoffs estimated per subject over the entire saved nonrigid field; J<=0 excluded. Strict inequalities; no magnitude threshold or connected-component filtering.\n'
        'Magnitude is Euclidean norm of residual nonrigid pull displacement in mm, excluding rigid movement. It measures the registration displacement required at selected fixed-grid voxels, not measured longitudinal tissue movement. J>1 expansion refers to the pull map; it does not directly establish forward anatomical tissue expansion.\n'
        'jacobian_region_* = all selected voxels. intact_after_registration_* = selected region intersected with warped intact mask in fractured fixed space. Floor scopes use ipsilateral floor labels: fracture plus remaining floor; triple intersection also provided. Floor uses saved crop/mirror mapping. Percentile cutoffs are NOT refit within these masks.\n'
        'Magnitude mean/std/min/max and P50/P75/P95/P97.5/P99/P99.9 are recomputed within each selected region/intersection. These magnitude percentiles differ from Jacobian selection percentiles. std uses ddof=0; empty regions have zero counts and blank statistics.\n'
        'Support and overlap volumes are in mm3. Summary reports median subject-level statistics and valid-subject counts for P95. Annotated CSV adds one description row after header (pandas skiprows=[1]).\n')
    for r in summary:print(r['region_type'],r['tail_percentile'],'whole-region P95',r['median_jacobian_region_magnitude_p95_mm'],'intact-intersection P95',r['median_intact_after_registration_magnitude_p95_mm'])

if __name__=='__main__':main()
