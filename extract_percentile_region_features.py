"""Features within a high-magnitude region selected by a whole-field percentile.

python extract_percentile_region_features.py
Default: each subject's P99 over the WHOLE saved nonrigid field, strict
magnitude > that cutoff. Recompute magnitude/Jacobian statistics within the ROI.
No floor mask, connected-component filtering, registration or model fitting.
--cutoff-mode pooled instead uses one pooled-voxel percentile cutoff shared by
all subjects (descriptive/transductive; do not fit that cutoff outside CV when
evaluating prediction). --fixed-threshold-mm overrides either percentile mode.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from extract_registration_features import ROOT, region_features, orbital_volume_features, write_csv


def load_subject(case, root):
    folder=root/case['patient_id'];meta=json.loads((folder/'registration_metadata.json').read_text())
    if meta['fracture_side']!=case['fracture_side'].lower():raise ValueError('CSV/registration side mismatch')
    d=folder/meta['intact_to_fractured_output']
    image=sitk.ReadImage(str(d/'nonrigid_magnitude_mm.nii.gz'))
    jac=sitk.ReadImage(str(d/'nonrigid_pull_jacobian.nii.gz'))
    if image.GetSize()!=jac.GetSize() or any(not np.allclose(getattr(image,k)(),getattr(jac,k)()) for k in ('GetOrigin','GetSpacing','GetDirection')):
        raise ValueError(f"Field grid mismatch: {case['patient_id']}")
    m=sitk.GetArrayFromImage(image);j=sitk.GetArrayFromImage(jac)
    if not np.isfinite(m).all() or not np.isfinite(j).all() or (m<0).any():raise ValueError('Invalid fields')
    voxel_volume=float(abs(np.linalg.det(np.array(image.GetDirection()).reshape(3,3)@np.diag(image.GetSpacing()))))
    return meta,m,j,voxel_volume


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--registration-dir',type=Path,default=ROOT/'checkpoints/orbital_registration_-1000_1000_hu_96')
    p.add_argument('--csv-file',type=Path,default=ROOT/'patient_level_data_with_orbital_volumes_dataset007.csv')
    p.add_argument('--output-dir',type=Path,default=ROOT/'checkpoints/registration_features_-1000_1000_hu_96_p99_region')
    p.add_argument('--region-percentile',type=float,default=99)
    p.add_argument('--cutoff-mode',choices=('per_subject','pooled'),default='per_subject')
    p.add_argument('--fixed-threshold-mm',type=float,help='Use one specified strict magnitude cutoff instead of estimating a percentile')
    p.add_argument('--magnitude-thresholds',type=float,nargs='+',default=[0.5,1,1.5,2,3,3.5,4,4.5,5])
    p.add_argument('--jacobian-lower-thresholds',type=float,nargs='+',default=[0.5,0.8,0.9])
    p.add_argument('--jacobian-upper-thresholds',type=float,nargs='+',default=[1.1,1.2,1.5])
    p.add_argument('--jacobian-deviation-thresholds',type=float,nargs='+',default=[0.1,0.2,0.5])
    args=p.parse_args()
    if not 0<=args.region_percentile<100:p.error('Region percentile must be in [0,100)')
    if args.fixed_threshold_mm is not None and (not np.isfinite(args.fixed_threshold_mm) or args.fixed_threshold_mm<0):p.error('Invalid fixed threshold')
    for name in ('magnitude_thresholds','jacobian_lower_thresholds','jacobian_upper_thresholds','jacobian_deviation_thresholds'):
        values=getattr(args,name)
        if any(not np.isfinite(t) or t<0 for t in values):p.error('Invalid threshold list')
        setattr(args,name,sorted(set(values)))
    with args.csv_file.open(newline='',encoding='utf-8-sig') as f:cases=list(csv.DictReader(f))
    if not cases or len({c['patient_id'] for c in cases})!=len(cases):raise ValueError('Need unique subject rows')
    shared=args.fixed_threshold_mm
    if shared is None and args.cutoff_mode=='pooled':
        all_values=[load_subject(c,args.registration_dir)[1].ravel() for c in cases]
        shared=float(np.percentile(np.concatenate(all_values),args.region_percentile))
    rows=[];definitions=None
    for case in cases:
        meta,m,j,v=load_subject(case,args.registration_dir)
        cutoff=float(np.percentile(m,args.region_percentile)) if shared is None else shared
        roi=m>cutoff;n=int(roi.sum());positive=roi&(j>0)
        row=dict(patient_id=case['patient_id'],enophthalmos=int(case['enophthalmos']),fracture_side=meta['fracture_side'],
            cutoff_mode='fixed_mm' if args.fixed_threshold_mm is not None else args.cutoff_mode,
            selection_percentile=args.region_percentile if args.fixed_threshold_mm is None else None,
            magnitude_cutoff_mm=cutoff,whole_field_voxel_count=int(m.size),selected_region_fraction=n/m.size,
            voxel_volume_mm3=v,registration_hu_min=meta['arguments'].get('hu_min'),registration_hu_max=meta['arguments'].get('hu_max'))
        descriptions=dict(patient_id='Subject identifier.',enophthalmos='Binary outcome, not used for feature calculations.',
            fracture_side='Fixed fractured side.',cutoff_mode='How cutoff was set: per-subject percentile, pooled percentile or fixed mm.',
            selection_percentile='Whole-field percentile used to define cutoff; blank for user-specified mm threshold.',
            magnitude_cutoff_mm='Fixed cutoff for this subject (mm); ROI is magnitude STRICTLY greater than this value. Percentile evaluated once before ROI selection.',
            whole_field_voxel_count='All saved crop voxels, including background and weakly constrained regions.',
            selected_region_fraction='Selected voxel count / whole-field voxel count.',voxel_volume_mm3='Physical volume per field voxel (mm³).',
            registration_hu_min='Registration HU clip lower limit.',registration_hu_max='Registration HU clip upper limit.')
        if n:
            features,desc=region_features(m,j,roi,v,'selected_region',args)
        else:
            # Preserve identical schema for empty regions; statistics undefined.
            features,desc=region_features(np.zeros(1),np.ones(1),np.ones(1,dtype=bool),v,'selected_region',args)
            features={k:(0 if k.endswith('_voxel_count') or k.endswith('_volume_mm3') else None) for k in features}
        row.update(features);descriptions.update({k:val+' Region is selected using the saved whole-field cutoff, not floor masks.' for k,val in desc.items()})
        for name,value,description in (
            ('jacobian_expansion_volume_mm3',float(np.maximum(j[positive]-1,0).sum()*v),'Integral sum(max(J−1,0)) × voxel volume over selected positive-J voxels (mm³); pull-map expansion.'),
            ('jacobian_compression_volume_mm3',float(np.maximum(1-j[positive],0).sum()*v),'Integral sum(max(1−J,0)) × voxel volume over selected positive-J voxels (mm³); pull-map compression.'),
            ('jacobian_expansion_support_volume_mm3',float((roi&(j>1)).sum()*v),'Physical volume of selected voxels with J>1, not integrated change.'),
            ('jacobian_compression_support_volume_mm3',float((roi&(j>0)&(j<1)).sum()*v),'Physical volume of selected voxels with 0<J<1; J<=0 excluded.')):
            row['selected_region_'+name]=value;descriptions['selected_region_'+name]=description
        volumes,desc=orbital_volume_features(args.registration_dir/case['patient_id'],meta['intact_to_fractured_output'])
        row.update(volumes);descriptions.update(desc)
        if definitions is not None and descriptions!=definitions:raise ValueError('Inconsistent definitions')
        definitions=descriptions;rows.append(row)
        print(f"{case['patient_id']}: magnitude > {cutoff:.4f} mm, region {n:,}/{m.size:,} voxels",flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    columns=list(rows[0])
    write_csv(args.output_dir/'registration_features.csv',rows,columns)
    write_csv(args.output_dir/'registration_features_with_descriptions.csv',[definitions,*rows],columns)
    write_csv(args.output_dir/'feature_descriptions.csv',[dict(feature=k,description=definitions[k]) for k in columns],['feature','description'])
    (args.output_dir/'config.json').write_text(json.dumps(dict(arguments=vars(args),shared_cutoff_mm=shared),default=str,indent=2))
    (args.output_dir/'README.txt').write_text(
        'ROI uses magnitude strictly above a whole-field percentile cutoff; default per-subject P99. No floor mask or connected-component filtering.\n'
        'All selected_region_* magnitude percentiles and Jacobian summaries are calculated AFTER region selection. E.g. selected_region_magnitude_p95_mm is P95 within the selected top-magnitude region.\n'
        'Jacobian integral volumes exclude nonpositive J; nonpositive counts are saved as QC features. Pull-map changes are not forward tissue-volume changes.\n'
        'Whole-field percentile selection includes background and weakly constrained regions. Ties can change ROI size. Empty ROI: zero counts/volumes, blank statistics/fractions.\n'
        'Numeric CSV contains only subject rows. Annotated CSV adds one description row after header; pandas skiprows=[1].\n'
        'Pooled percentile mode uses all subjects and must be fit within training folds if used for prediction; this script is descriptive feature extraction.\n')
    print(f'Saved {len(rows)} subjects and {len(columns)} columns to {args.output_dir}')


if __name__=='__main__':main()
