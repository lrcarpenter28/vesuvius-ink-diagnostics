"""Offline audit. Compare inputs to fusion, not accuracy. No coordinates emitted."""
from pathlib import Path
import numpy as np, json, hashlib
p=Path("data/phase3_3d_scout/wave7b_stage0_cache")
dest=Path(__file__).resolve().parent
def sha(f):
    with Path(f).open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
out={}
for scroll in ['PHerc1447','PHerc0841']:
    sums=[]; sizes=[]; hashes=[]
    for geom in sorted((p/scroll).glob('cube_*_geom.npz')):
        base=str(geom)[:-len('geom.npz')]
        with np.load(geom) as g, np.load(base+'preds.npz') as t, np.load(base+'t33.npz') as z:
            m=g['mask_np'].astype(bool)
            a=t['p_t32'].astype('f4')
            b=t['p_t32b'].astype('f4')
            c=z['p_t33'].astype('f4')
            assert a.shape==b.shape==c.shape==m.shape and m.any()
            orig=.5*(a+b)
            alt=.5*(a+(.125+.75*np.clip((c-.025)/.925,0,1)))
            err=np.abs(orig[m]-alt[m])
            assert np.isfinite(err).all()
            sums.append([err.size,int(np.count_nonzero(err)),float(err.sum(dtype='f8')),float(err.max()),float(err.mean(dtype='f8'))])
            sizes.append(sum(Path(base+k).stat().st_size for k in ['geom.npz','surf.npz','preds.npz'])+2*256**3)
            hashes.append([sha(base+k) for k in ['preds.npz','t33.npz']])
    assert len(sums)==16
    ar=np.asarray(sums)
    out[scroll]=dict(n=len(sums),changed_cubes=int(np.sum(ar[:,3]>0)),n_valid=int(ar[:,0].sum()),changed=int(ar[:,1].sum()),
        avg_abs=float(ar[:,2].sum()/ar[:,0].sum()),mean_of_cube_mae=float(ar[:,4].mean()),max_abs=float(ar[:,3].max()),disk_42_GiB_proxy=float(np.mean(sizes)*42/2**30),prediction_hashes=hashes)
    print(scroll, {k:v for k,v in out[scroll].items() if k!='prediction_hashes'},flush=True)
(dest/'cache.json').write_text(json.dumps(out,indent=2))

