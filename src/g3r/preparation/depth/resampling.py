import numpy as np

def nearest_pixel_center(depth, width=256, height=192):
    yy = np.floor((np.arange(height)+.5)*depth.shape[0]/height).astype(int)
    xx = np.floor((np.arange(width)+.5)*depth.shape[1]/width).astype(int)
    return depth[yy[:,None],xx[None,:]]
