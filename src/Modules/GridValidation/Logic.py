import numpy as np

import src.Utils.Image as I
import src.Utils.ColorChart as CC
import src.Utils.Utils as U

def validate_grid(grid:CC.Grid, img:I.Image, thres:float=10.0)->bool:
    """Validates a grid. Computes the pairwise distances between the ab-chromaticities of the found quadrilaterals. Grid is valid if median is greater than the threshold. 

    Args:
        Grid (CC.Grid): Grid with  found quadrilaterals.
        img (I.Image): Image.
        thres (float, optional): Minimal median pairwise distance of patch colors. Defaults to 10.0.

    Returns:
        bool: True if grid is valid.
    """
    lab = img.lab    
    
    quad_colors_lab = []

    for quad in grid.to_list():
        coords = quad.coords
        #* clip coords that are outside of image bounds
        coords = U.clip_coords(coords, img.shape)
        pixels_lab = lab[coords[:,1], coords[:,0]]
        mean_lab = np.mean(pixels_lab, axis=0)
        quad_colors_lab.append(mean_lab)
    
    color_dists=[]

    for i, a_lab in enumerate(quad_colors_lab[:-1]):
        for b_lab in quad_colors_lab[i+1:]:
            # dist in a and b plane
            dist = U.euclid_dist(a_lab[1:], b_lab[1:])
            color_dists.append(dist)

    median_color_dist = np.median(color_dists)

    return median_color_dist  >= thres
