import numpy as np

import src.Utils.Image as I
import src.Utils.ColorChart as CC
import src.Utils.Utils as U

class ColorExtractor():

    def __init__(self, img:I.Image):
        self._img = img

    
    def extract_colors(self, cc:CC.ColorChart):
        d = cc.a/2.0

        for i,j in cc.iter_grid():
            corners = cc.project_corners(i, j, d)
            patch_coords = U.clip_coords(
                U.get_polygon_coords(corners), self._img.shape
            )

            pixels = self._img.rgb[patch_coords[:,1], patch_coords[:,0]]
            col_mean = np.mean(pixels, axis=0)
            cc[i,j].rgb = col_mean
            cc[i,j].lab = U.srgb2lab(col_mean, scale=255.0)
            

            

