"""Individual nonrigid magnitude, Jacobian and vector PNGs on CT."""
import argparse
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--registration-dir',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--both-directions',action='store_true')
    ap.add_argument('--vector-scale',type=float,default=5,help='Arrow display multiplier')
    ap.add_argument('--vector-step',type=int,default=5,help='Arrow spacing in voxels')
    a=ap.parse_args()
    if a.vector_scale<=0 or a.vector_step<1:ap.error('Arrow scale and step must be positive')
    a.output_dir.mkdir(parents=True,exist_ok=True);count=0
    for metadata in sorted(a.registration_dir.glob('*/registration_metadata.json')):
        meta=json.loads(metadata.read_text());pid=metadata.parent.name
        directions=['left_to_right','right_to_left'] if a.both_directions else [meta['intact_to_fractured_output']]
        for direction in directions:
            folder=metadata.parent/direction
            def read(name):return sitk.ReadImage(str(folder/(name+'.nii.gz')))
            ct=sitk.GetArrayFromImage(read('fixed_ct'));mask=sitk.GetArrayFromImage(read('fixed_mask'))>0
            magnitude=sitk.GetArrayFromImage(read('nonrigid_magnitude_mm'));jac=sitk.GetArrayFromImage(read('nonrigid_pull_jacobian'))
            field=read('pull_field_nonrigid_mm');basis=np.array(field.GetDirection()).reshape(3,3)@np.diag(field.GetSpacing())
            delta=np.einsum('ij,...j->...i',np.linalg.inv(basis),sitk.GetArrayFromImage(field))[...,::-1]
            center=np.round(np.argwhere(mask).mean(axis=0)).astype(int)
            for axis,plane in enumerate(['axial','coronal','sagittal']):
                def sl(value):return np.take(value,int(center[axis]),axis=axis)
                for kind in ['magnitude','jacobian','vectors']:
                    fig,ax=plt.subplots(figsize=(6,6));ax.imshow(sl(ct),cmap='gray',vmin=-500,vmax=500,origin='lower')
                    ax.contour(sl(mask),levels=[.5],colors=['magenta'],linewidths=.8)
                    if kind=='vectors':
                        remain=[d for d in range(3) if d!=axis];yy,xx=np.indices(sl(ct).shape);sample=(slice(None,None,a.vector_step),)*2
                        ax.quiver(xx[sample],yy[sample],sl(delta[...,remain[1]])[sample]*a.vector_scale,sl(delta[...,remain[0]])[sample]*a.vector_scale,color='cyan',angles='xy',scale_units='xy',scale=1,width=.004)
                    else:
                        values=sl(magnitude if kind=='magnitude' else jac)
                        heat=ax.imshow(values,origin='lower',cmap='inferno' if kind=='magnitude' else 'RdBu',vmin=0,vmax=max(float(np.percentile(magnitude,99)),.1) if kind=='magnitude' else 2,alpha=.65)
                        fig.colorbar(heat,ax=ax,fraction=.045,label='mm' if kind=='magnitude' else 'det(I + du/dx)')
                    ax.set_title(f'{pid} | {direction} | {plane} | {kind}');ax.axis('off')
                    fig.text(.5,.02,'Nonrigid pull field; mask=magenta'+(f'; arrows x{a.vector_scale:g}, in-plane only' if kind=='vectors' else ''),ha='center',fontsize=8)
                    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(a.output_dir/f'{pid}_{direction}_{plane}_{kind}.png',dpi=150);plt.close(fig);count+=1
    if count==0:raise ValueError('No registration metadata found')
    print(f'Saved {count} images to {a.output_dir}')

if __name__=='__main__':main()
