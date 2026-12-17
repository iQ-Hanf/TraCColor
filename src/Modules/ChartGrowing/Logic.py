import src.Utils.Utils as U
import src.Utils.ColorChart as CC

import numpy as np
from itertools import cycle

class Grower():
        
    def __init__(self, cc, img, grow_shape=None):
        self.cc = cc 
        self.img = img
        self.lab = img.lab
        self.grown = False
        self.grow_shape = grow_shape
        
        self.max_label = (cc.shape[0]*cc.shape[1])+1
        
        # grids inclduing the binary masks of patches and 
        self.color_dists_cc = []
        self.color_stds_cc = []
        for i,j in cc.iter_grid():
            #! CLIP COORDS
            patch_mask = CC.get_patch_mask(
                cc[i,j].corners, 
                img.shape,
                clip_coords=True
            )

            extend_corners = self.cc.project_corners(i,j, d=(1.0-self.cc.a))
            #* clip extends coordinates to image size
            extend_mask = CC.get_patch_mask(extend_corners, shape=img.shape, clip_coords=True)
            edge_mask = extend_mask ^ patch_mask # XOR

            color_dist = self._dist_color(patch_mask, edge_mask)
            color_std = self._std_color(patch_mask)
            
            self.color_dists_cc.append(color_dist)
            self.color_stds_cc.append(color_std)

        # order directions: up, right, bottom, left
        self.grow_direction = {"up":True, "right":True, "down":True, "left":True}

        if self.cc.shape[0] > self.cc.shape[1]:
            self.growing_order = ["up", "down", "left", "right"]
        else:
            self.growing_order = ["left", "right", "up", "down"]
        

    def grow(self):
        i = 0
        for direction in cycle(self.growing_order):
            if i >= 10:
                break
            if not np.any(list(self.grow_direction.values())):
                break
            
            if not self.grow_direction[direction]:
                continue
            
            if direction == "up":
                x = self.cc.limits_x
                y = self.cc.limits_y[0]-1
                vertical = True
            elif direction == "down":
                x = self.cc.limits_x
                y = self.cc.limits_y[1]+1 
                vertical = True
            elif direction == "left":
                x = self.cc.limits_x[0]-1
                y = self.cc.limits_y
                vertical = False
            else:
                x = self.cc.limits_x[1]+1
                y = self.cc.limits_y
                vertical = False
            
            has_grown = self._grow_direction(x,y)
            if has_grown: # added a row or a column to cc
                if vertical: # added row -> check columns again
                    self.grow_direction["left"] = True
                    self.grow_direction["right"] = True
                else: # added column -> check rows again
                    self.grow_direction["up"] = True
                    self.grow_direction["down"] = True
            self.grow_direction[direction] = has_grown
            i += 1

    def _valid_coords(self, coords:list)->bool:
        coords = np.array(coords)
        coords = coords.reshape(-1,2)

        x_in_range = (np.all(coords[:,0]>=0))\
                    & (np.all(coords[:,0]<self.img.shape[1]))
        y_in_range = (np.all(coords[:,1]>=0))\
                    & (np.all(coords[:,1]<self.img.shape[0]))

        return (x_in_range&y_in_range)
    
    def _grow_direction(self, x, y):
        
        if isinstance(x, tuple):
            patches_xy_list = [(i, y) for i in range(x[0], x[1]+1)]
        else:
            patches_xy_list = [(x, j) for j in range(y[0], y[1]+1)]
    
        ### NEW PATCHES
        n_patches = len(patches_xy_list)
        corners_list = [ self.cc.project_corners(patch_x, patch_y, self.cc.a)\
            for (patch_x, patch_y) in patches_xy_list
        ]
        
        # stop if patches are out of image bounds
        if not self._valid_coords(corners_list):
            return False

        extends_list = [ self.cc.project_corners(patch_x, patch_y, d=(1.0-self.cc.a))\
            for (patch_x, patch_y) in patches_xy_list
        ]

        mean_color_dists_cc = np.mean(self.color_dists_cc)
        std_color_dists_cc = np.std(self.color_dists_cc)

        #* 1.0*std
        scale_color_dist = 1.0
        thres_color_dist = mean_color_dists_cc - (scale_color_dist*std_color_dists_cc)
        
        mean_color_stds_cc = np.mean(self.color_stds_cc, axis=0)
        std_color_stds_cc = np.std(self.color_stds_cc, axis=0)
        

        #* 1.0*std
        scale_color_std = 1.0
        thres_color_std = mean_color_stds_cc + (scale_color_std*std_color_stds_cc)

        votes = 0
        color_dists_patches = []
        color_stds_patches = []
        
        for corners, extends in zip(corners_list, extends_list):
            patch_mask = CC.get_patch_mask(corners, self.img.shape, clip_coords=False)
            #* only clip coords of extends 
            #* (only extends are allowed to not lie completely in the image)
            extend_mask = CC.get_patch_mask(extends, self.img.shape, clip_coords=True)
            edge_mask = extend_mask ^ patch_mask # XOR

            color_dist = self._dist_color(patch_mask, edge_mask)
            color_std = self._std_color(patch_mask)

            color_dists_patches.append(color_dist)
            color_stds_patches.append(color_std)

            voting_color_dist = color_dist >= thres_color_dist
            
            voting_color_std = np.all(color_std <= thres_color_std)
            
            votes += int((voting_color_dist&voting_color_std))

        add_patches = votes >= int((n_patches/2.0))
        
        if add_patches:
            self.grown = True
            # append new color dists and stds
            self.color_dists_cc += color_dists_patches
            self.color_stds_cc += color_stds_patches

            # add patches to colorchart
            # tolist to convert np.int64 in int
            for patch_xy, corners in zip(patches_xy_list, corners_list):
                self.max_label += 1
                patch= CC.Patch(
                    label=self.max_label, 
                    corners=corners,
                    cc=self.cc
                )
                self.cc[*patch_xy] = patch

        return add_patches


    def _dist_color(self,patch_mask, edge_mask):
        patch_mean = np.mean(self.lab[patch_mask], axis=0)
        edge_mean = np.mean(self.lab[edge_mask], axis=0)
        dist = U.euclid_dist(patch_mean, edge_mean)
        return dist

    def _std_color(self, patch_mask):
        patch_std = np.std(self.lab[patch_mask], axis=0)
        return patch_std
        


