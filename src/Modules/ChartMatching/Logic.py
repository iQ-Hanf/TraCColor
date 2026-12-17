import src.Utils.ColorChart as CC
import src.Utils.Utils as U

import numpy as np

class ChartMatcher():

    def __init__(self, ccms:list[CC.ColorChart], img:np.ndarray=None):
        self._ccms = ccms
        self.img = img 

        # color grids as numpy array
        self._ccm_grids = [ChartMatcher._build_color_grid(ccm) for ccm in self._ccms]

    @property
    def ccms(self):
        return self._ccms

    @staticmethod
    def _build_color_grid(cc:CC.ColorChart):
        color_grid = np.empty(
            (cc.shape[1], cc.shape[0], 3), 
            dtype=float
        )

        for x,y in cc.iter_grid():
            i = x-cc.limits_x[0]
            j = y-cc.limits_y[0]
            color_grid[j,i] = cc[x,y].lab

        return color_grid

    def match(self, cc:CC.ColorChart)->CC.ColorChart:
        color_grid_cc = ChartMatcher._build_color_grid(cc)
        result = {
            "ccm": None,
            "i": None,
            "dist": np.inf,
            "rotation": 0,
            "x_trans": 0,
            "y_trans":0 
        }
        # iterate of colorchart models
        for i, ccm_grid in enumerate(self._ccm_grids):
            ccm_name = self._ccms[i].name
            color_grid_ccm = np.array(ccm_grid, dtype=float)
            
            w_ccm = color_grid_ccm.shape[1]
            h_ccm = color_grid_ccm.shape[0]
            n_patches_ccm = w_ccm*h_ccm

            # iterate over 90° rotations
            for rotation in range(0,4): # 4

                w_cc = color_grid_cc.shape[1]
                h_cc = color_grid_cc.shape[0]

                h_steps = h_cc+h_ccm-1
                w_steps = w_cc+w_ccm-1

                for h in range(h_steps):

                    y_start_ccm = max((0, h - h_cc + 1))
                    y_start_cc = max((0, h_cc - h - 1))

                    y_stop_ccm = min(h_ccm, h+1)
                    y_stop_cc = min((h_cc, h_cc+h_ccm-h-1))

                    for w in range(w_steps):
                        x_start_ccm = max((0, w - w_cc + 1))
                        x_start_cc = max((0, w_cc - w - 1))

                        x_stop_ccm = min((w_ccm, w+1))
                        x_stop_cc = min((w_cc, w_cc+w_ccm-w-1))

                        slice_cc = color_grid_cc[y_start_cc:y_stop_cc, x_start_cc:x_stop_cc]
                        slice_ccm = color_grid_ccm[y_start_ccm:y_stop_ccm, x_start_ccm:x_stop_ccm]

                        color_vec_cc = slice_cc.reshape(-1, 3)
                        color_vec_ccm = slice_ccm.reshape(-1, 3)

                        n_no_overlap = n_patches_ccm - len(color_vec_cc)

    
                        color_img = np.zeros((2,len(color_vec_cc),3),dtype=float)
                        color_img[0]=color_vec_cc
                        color_img[1]=color_vec_ccm

                        dists = U.euclid_dist(
                            color_vec_cc, 
                            color_vec_ccm,
                            axis=1
                        )

                        dist = np.sum(dists)
                        # penalize no overlapping patches
                        dist += n_no_overlap * 100.0 

                        #dist = np.mean(dists)
                        if dist < result["dist"]:
                            result = {
                                "name": ccm_name,
                                "i": i,
                                "dist": dist,
                                "rotation": rotation,
                                "cc": {
                                    "x_start": x_start_cc,
                                    "x_stop": x_stop_cc,
                                    "y_start": y_start_cc,
                                    "y_stop": y_stop_cc
                                },
                                "ccm": {
                                    "x_start": x_start_ccm,
                                    "x_stop": x_stop_ccm,
                                    "y_start": y_start_ccm,
                                    "y_stop": y_stop_ccm
                                },
                            }
                # rotate color checker
                color_grid_cc = np.rot90(color_grid_cc, axes=(0,1))

        # build new colorchart 
        ccm = self._ccms[i]
        shape = ccm.shape
        H = cc.H

        # update homography
        # homography update is done in 3 steps:
        # 1. shift negative offsets to 0,0 in orientation of cc in image
        #    using a translation matrix with params t_x_off, t_y_off
        # 2. rotate the cc from image orientation to orientation of ccm
        #    using a rotation matrix with param rot
        # 3. transalte the rotated cc to the overlap with the right patches of
        #    the ccm using a translation matrix with params t_x, t_y
        # the whole process is coded in the inverted matrix U_inv 

        # 1. transalte the negative offset to 0,0 in image orientation
        t_x_off = - cc.limits_x[0]
        t_y_off = - cc.limits_y[0]

        # 2. rotation
        rot_steps = result["rotation"]
        rot = -1.5708*result["rotation"] # 1.5708 rad approx 90 degree
        c = np.round(np.cos(rot), decimals=10)
        s = np.round(np.sin(rot), decimals=10)
        # 3. translate the upper left patch to coordinate 0,0 
        # in rotated orientation
        t_x = result["ccm"]["x_start"]-result["cc"]["x_start"]
        t_y = result["ccm"]["y_start"]-result["cc"]["y_start"]
        if rot_steps == 1:
            # cc is vertical: (x,y) = (cols, rows)
            t_y += cc.shape[0]-1
        elif rot_steps == 2:
            # cc is horizontal: (x,y) = (rows, cols) 
            t_x += cc.shape[0]-1
            t_y += cc.shape[1]-1
        elif rot_steps == 3:
            # cc is vertical: (x,y) = (cols, rows)
            t_x += cc.shape[1]-1
        else:
            # cc is horizontal: (x,y) = (rows, cols)
            pass 

        U_inf = np.array([
            [c, s, (-(c*t_x)-(s*t_y)-t_x_off)],
            [-s, c, ((s*t_x)-(c*t_y)-t_y_off)],
            [0.0, 0.0, 1.0]
        ])

        H_U = H @ U_inf 
        
        cc_new = CC.ColorChart(
            label = cc.label,
            homography = H_U,
            alpha = cc.alpha,
            shape = shape,
            name= result["name"]
        )

        cc_new.fill_missing()
        return cc_new
        
