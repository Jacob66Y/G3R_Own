from pathlib import Path
from functools import lru_cache

def uniform(n,k):
 import numpy as np
 return np.round(np.linspace(0,n-1,min(n,k))).astype(int).tolist()

def normalize_camera(r,i):
 import numpy as np
 from PIL import Image
 r=dict(r);r['index']=i
 with Image.open(r['rgb']) as im:w,h=im.size
 k=np.asarray(r.get('intrinsics_rgb_pixels',r.get('intrinsics_depth_pixels')),float) if ('intrinsics_rgb_pixels' in r or 'intrinsics_depth_pixels' in r) else np.asarray(r['intrinsics_normalized'])*np.array([[w],[h],[1]])
 r.update(width=w,height=h,intrinsics_rgb_pixels=k.tolist(),intrinsics_normalized=(k/np.array([[w],[h],[1]])).tolist())
 r.setdefault('depth_scale',.001 if Path(r['depth']).suffix=='.png' else 1.)
 return r

def depth(r):
 return _depth_cached(r['depth'],r.get('depth_scale',.001 if Path(r['depth']).suffix=='.png' else 1.))

@lru_cache(maxsize=256)
def _depth_cached(path,scale):
 import numpy as np
 from PIL import Image
 p=Path(path)
 if p.suffix=='.npy':a=np.load(p)
 elif p.suffix=='.npz':
  with np.load(p) as z:a=z['depth_m' if 'depth_m' in z.files else 'depth']
 else:a=np.asarray(Image.open(p))
 return np.asarray(a,np.float32)*scale
