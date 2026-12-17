"""Compare Jacobian expansion/compression percentile regions with floor and warped intact masks."""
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
    p.add_argument('--output-dir',type=Path,default=ROOT/'checkpoints/jacobian_percentile_overlap_-1000_1000_hu_96')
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
                rows.append(r)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(a.output_dir/'overlap_per_subject.csv',rows,list(rows[0]))
    summary=[]
    for kind in ('expansion','compression'):
        for q in qs:
            group=[r for r in rows if r['tail_percentile']==q and r['region_type']==kind]
            cutoffs=[x['jacobian_cutoff'] for x in group if x['jacobian_cutoff'] is not None]
            r=dict(region_type=kind,tail_percentile=q,subjects=len(group),median_jacobian_cutoff=float(np.median(cutoffs)) if cutoffs else None,
                   median_region_voxels=float(np.median([x['region_voxel_count'] for x in group])),median_region_volume_mm3=float(np.median([x['region_volume_mm3'] for x in group])))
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
    descriptions={
        'patient_id':'Subject identifier.', 'fracture_side':'Fixed fractured side.', 'enophthalmos':'Clinical outcome; not used for extraction.',
        'region_type':'Expansion: J>1 population. Compression: 0<J<1 population. Nonpositive J excluded.',
        'tail_percentile':'Severity percentile q: expansion selects J>Pq within J>1; compression selects J<P(100-q) within 0<J<1.',
        'jacobian_cutoff_percentile':'Percentile of eligible Jacobian population used for cutoff.',
        'jacobian_cutoff':'Dimensionless per-subject cutoff; strict > for expansion, strict < for compression. Blank if no eligible voxels.',
        'eligible_voxel_count':'Number of voxels in the appropriate expansion or positive-compression population across the entire saved field.',
        'nonpositive_jacobian_voxel_count':'Whole-field J<=0 count, flagged separately and excluded from selection.',
        'region_voxel_count':'Count of selected high-expansion or high-compression voxels.',
        'region_volume_mm3':'Selected voxel count times physical voxel volume; spatial support volume.',
        'voxel_volume_mm3':'Physical voxel volume in mm3.',
        'floor_source_voxel_count':'Ipsilateral fracture plus remaining-floor voxels before cropping.',
        'integrated_jacobian_change_mm3':'Sum(abs(J-1))*voxel volume in selected region; pull-map change integral, distinct from support volume and forward tissue-volume change.'}
    for name in masks:
        descriptions[name+'_voxel_count']='Mask voxel count in saved fixed crop: '+name+'.'
        descriptions[name+'_overlap_voxels']='Intersection voxel count between selected Jacobian region and '+name+'.'
        descriptions[name+'_overlap_volume_mm3']='Intersection voxel count times voxel volume (mm3).'
        descriptions[name+'_coverage_fraction']='Intersection divided by mask voxels in crop (0-1); blank for empty mask.'
        descriptions[name+'_fraction_of_selected_region']='Intersection divided by selected region voxels (0-1); blank for empty region.'
    assert set(descriptions)==set(rows[0])
    write_csv(a.output_dir/'overlap_with_descriptions.csv',[descriptions,*rows],list(rows[0]))
    write_csv(a.output_dir/'feature_descriptions.csv',[dict(feature=k,description=descriptions[k]) for k in rows[0]],['feature','description'])
    (a.output_dir/'README.txt').write_text(
        'Cutoffs are calculated independently per subject, over eligible voxels in the WHOLE saved nonrigid Jacobian crop, including background/weakly constrained regions. No magnitude selection, floor restriction, or connected-component filtering is applied before threshold estimation.\n'
        'For q=95,97.5,99,99.9: expansion selects J>Pq(J|J>1); compression selects 0<J<P(100-q)(J|0<J<1). Thus both select the strongest 5%,2.5%,1%,0.1% of their respective populations, subject to ties. J<=0 is excluded and counted separately. These are conditional, not whole-population percentiles.\n'
        'Floor means ipsilateral fractured-side floor (fracture plus remaining floor), transformed only by saved crop offsets and mirroring. Intact-after-registration is warped_mask in the intact-to-fractured output, including rigid and nonrigid alignment. floor_and_intact_after_registration is the triple intersection.\n'
        'Counts/volumes describe spatial support. Integrated change=sum(abs(J-1))*voxel volume is reported separately. J is the NONRIGID PULL-map determinant; expansion/compression are pull-map quantities, not direct forward tissue-volume changes.\n'
        'Summary uses subject medians. Annotated CSV has a description row after header; skiprows=[1] with pandas.\n')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(12,5));FigureCanvasAgg(fig)
    for ax,kind in zip(fig.subplots(1,2),('expansion','compression')):
        group=[r for r in summary if r['region_type']==kind]
        for name,label in [('whole_floor','Orbital floor'),('intact_after_registration','Intact after registration')]:
            ax.plot(qs,[r[name+'_median_overlap_voxels'] for r in group],marker='o',label=label)
        ax.set(title=kind.capitalize(),xlabel='Severity percentile (within eligible population)',ylabel='Median overlap voxels')
        ax.set_xticks(qs);ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(a.output_dir/'overlap_by_percentile.png',dpi=160)
    for r in summary:print(r['region_type'],r['tail_percentile'],'median region',r['median_region_voxels'],'floor',r['whole_floor_median_overlap_voxels'],'intact',r['intact_after_registration_median_overlap_voxels'])

if __name__=='__main__':main()
