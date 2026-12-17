from src.Utils.Utils import euclid_dist
from src.Utils import ColorChart as CC
import src.Utils.Image as I

import numpy as np
from itertools import combinations
import cv2 as cv
import numpy as np
from skimage.measure import LineModelND, ransac

def approx_line_ransac(points, thres=4.0):
    # robustly fit line only using inlier data with RANSAC algorithm
    model, inliers = ransac(
        data=points, 
        model_class=LineModelND, 
        min_samples=2, 
        residual_threshold=thres, 
        max_trials=1000,
        rng=42
    )
    # evaluate points using estimated model
    #* inliers of ransac are not guaranteed to be every point with resiudal <= thres
    residuals = model.residuals(points)
    inliers = residuals <= thres
    
    return model, inliers


class ChartBuilder():

    def __init__(self, img:I.Image):
        """Builds colorcharts from grids.
        1. Evaluates corners of segmented quadliterals by fitting lines in grid structure.
        2. Estimates alpha using cross ratio. Alpha is used for patch size estimation.
        3. Estimates homography from model space to image space.
        4. Builds patches using estimated alpha and homography.
        5. Build color chart out of patches.

        Args:
            img (I.Image): Image.
        """
        self._img = img

        self._mask_patches = None
        self._mask_corners = None
        self._grid_corners = None

        self._alphas = []
        self._alpha = None
        self._H = None

        self._result_img = np.zeros(self._img.shape, dtype=np.uint8)
        self._result_img[self._img.mask] = 255

    def build_chart(self, grid:CC.Grid)->CC.ColorChart:
        """ Builds colorchart from grid.

        Args:
            grid (CC.Grid): Grid.

        Returns:
            CC.ColorChart: Colorchart.
        """
        
        self._init_grid(grid)

        # evaluate corners using line fitting
        self._apply_on_grid(self._validate_corners)
        
        if np.sum(self._mask_corners) < 4:
            #print("Do not have enough valid points for homography estimation.")
            return None


        # estimate alphas using cross ratio
        self._apply_on_grid(self._estimate_alphas)

        if len(self._alphas) < 1:
            #print("Could not estimate alpha.")
            return None

        # estimate final alpha from all alphas
        self._estimate_alpha()
        # estimate homography
        self._estimate_homography()
        if self._H is None:
            #print("Could not estimate homography.")
            return None
        
        cc = self._build_chart(grid)
        return cc

    def _init_grid(self, grid:CC.Grid):  
        self._alphas = []
        self._alpha = None
        self._H = None

        # get patch positions in grid
        quads = grid.to_list()

        # boolean mask of shape (n x m) for every quadliteral (x,y)
        mask_patches = grid.mask
        #! swap x and y to be compatible with numpy's col first
        mask_patches = mask_patches.swapaxes(0,1)
        self._mask_patches = mask_patches
        
        # boolean mask of shape (n x m x 4) for every corner of patch (x,y)
        mask_corners = np.zeros((*mask_patches.shape, 4), dtype=bool)
        mask_corners[mask_patches] = True
        self._mask_corners = mask_corners
        
        # corner pixel coords in image
        grid_corners = np.empty(shape=(*mask_patches.shape, 4, 2), dtype=int)
        corners_list = np.array([quad.corners for quad in quads])
        grid_corners[mask_patches] = corners_list
        self._grid_corners = grid_corners

    def _swap_axes(self):
        self._mask_patches = self._mask_patches.swapaxes(0,1)
        self._mask_corners = self._mask_corners.swapaxes(0,1) 
        self._grid_corners = self._grid_corners.swapaxes(0,1)

    def _apply_on_grid(self, func:callable):
        ### iterate over rows of numpy arrays (more efficient) ### 
        func([(0,1), (3,2)]) # (TL, TR), (BL, BR)
        self._swap_axes()
        func([(0,3), (1,2)]) # (TL, BL), (TR, BR)
        self._swap_axes()

    
    def _validate_corners(self, corner_ids):
        """ Validate corners in grid.
        Corner is valid if it lies on fitted horizontal and vertical lines in grid.
        Lines fitted row-wise / column-wise in grid using RANSAC.

        Args:
            corner_ids (tuple[int]): IDs identifying corners TL, TR, BL, BR.
        """
        for i in range(self._mask_patches.shape[0]):
            # mask of found patches on current row
            mask_patches_curr = self._mask_patches[i,:] 

            # skip if less than 2 registred patches
            n_patches = np.sum(mask_patches_curr)
            if n_patches < 2:
                # whole row is outlier
                self._mask_corners[i,:] = False
                continue
                
            # get corner points in current row which are not outliers
            mask_corners_curr = self._mask_corners[i,:]
                
            # corner points of current row
            corners_curr = self._grid_corners[i,:][mask_patches_curr] 
                    
            for corner_pair in corner_ids:
                # reshape points (in grid) to list of points
                corners_array= corners_curr[:,corner_pair,:].reshape(-1,2)

                # get outlier mask of points
                model, inliers = approx_line_ransac(corners_array)
                
                # reshape back to grid
                inliers = inliers.reshape(n_patches, 2)
                    
                # stretch to row size
                mask_inl_curr = np.zeros(
                    (mask_patches_curr.shape[0],2), 
                    dtype=bool
                )

                # set inliers
                mask_inl_curr[mask_patches_curr] = inliers
                    
                # logical and with already current inliers
                mask_inl_curr = np.logical_and(
                    mask_inl_curr, mask_corners_curr[:,corner_pair]
                )
                # update inlier mask
                mask_corners_curr[:,corner_pair] = mask_inl_curr
                
    def _estimate_alphas(self, corner_ids):
        """ Estimate alphas from 4 valid corners each in grid. 

        Args:
            corner_ids (tuple[int]): IDs identifying corners TL, TR, BL, BR.
        """
        for i in range(self._mask_patches.shape[0]):
            # mask of found patches on current column
            mask_patches_curr = self._mask_patches[i,:] 
            # skip if less than 2 registred patches
            n_patches = np.sum(mask_patches_curr)
            if n_patches < 2:
                # need at least 2 patches for estimating cross_ratio
                continue
            
            # get corner points in current column which are not outliers
            mask_corners_curr = self._mask_corners[i,:]
            corners_curr = self._grid_corners[i,:]
            # iterate over left and right side 
            for corner_pair in corner_ids: # (tl, bl) (tr, br)
                mask_corners_array = mask_corners_curr[:,corner_pair]
                corners_array = corners_curr[:, corner_pair, :]
                corner_poss = np.argwhere(mask_corners_array)
                
                for ps_model in combinations(corner_poss, r=4):
                    ps_img = [corners_array[*p_model] for p_model in ps_model]
                    cr = ChartBuilder._cross_ratio(*ps_img)
                    alphas = ChartBuilder._get_alphas(*ps_model, cr)
                    
                    for alpha in alphas:
                        # patch size is assumed be greater than gap size
                        # so patch size has to fullfill: 0.5 < patch size < 1.0
                        if 0.5 < alpha < 1.0:
                            self._alphas.append(alpha)

    def _estimate_alpha(self):
        """ Estimate alpha as mean inside std of all estimated alphas from cross ratio.
        """
        alphas = np.array(self._alphas)
        
        mean_alpha = np.mean(alphas)
        std_alpha = np.std(alphas)
        
        scale = 1.0
        lower_bound = mean_alpha - scale*std_alpha
        upper_bound = mean_alpha + scale*std_alpha
        filtered_alphas = alphas[(lower_bound <= alphas)&(alphas <= upper_bound)]
        
        self._alpha = np.mean(filtered_alphas)
        

    def _estimate_homography(self):
        """ Estimates homography from valid corners using RANSAC.
        
        """
        # defines the translation of the center to the corresponding corner
        a = self._alpha/2.0

        center_trans = CC.center2corner_translation(a)
        
        corner_array_poss = np.argwhere(self._mask_corners)

        model_pts = []
        img_pts = []
        for corner_pos in corner_array_poss:
            #* swap y and x (index=[1,0]) here to be compatible with grid
            #* index=2 is index of corner (from 0 to 3)  
            corner_model_pos = corner_pos[[1,0]]+center_trans[corner_pos[2]]
            corner_img_pos = self._grid_corners[*corner_pos]
            
            model_pts.append(corner_model_pos)
            img_pts.append(corner_img_pos)
        
        model_pts = np.array(model_pts)
        img_pts = np.array(img_pts)

        H, inliers = cv.findHomography(
            srcPoints=model_pts,
            dstPoints=img_pts,
            method=cv.RANSAC,
            ransacReprojThreshold=4.0
        )
        self._H = H
    
    def _build_chart(self, grid:CC.Grid):
        """ Creates colorchart with patches by using homography projections.

        Args:
            grid (CC.Grid): Current grid.

        Returns:
            CC.ColorChart: Colorchart.
        """
        a = self._alpha/2.0
        center_trans = CC.center2corner_translation(a)
        
        # top left segmented patch of cc has coordinate (0,0)
        cc = CC.ColorChart(
            label=grid.label,
            homography=self._H,
            alpha=self._alpha,
        )
        
        label = 1
        for j in range(grid.shape[1]):
            for i in range(grid.shape[0]):
                corners = np.array([i,j])+center_trans
                corners_img = CC.project_points(corners, self._H) 
                patch = CC.Patch(label, corners_img, cc)
                cc[i,j] = patch 
                label += 1
    
        return cc
    
    @staticmethod
    def _cross_ratio(p1, p2, p3, p4):
        # points in image space
        nom = euclid_dist(p1,p2)*euclid_dist(p3,p4)
        denom = euclid_dist(p1,p3)*euclid_dist(p2,p4)
        return nom/denom

    @staticmethod
    def _get_n_eps_params(p1, p2):
        # points in model space
        eps = p2[1]-p1[1]

        n_beta = p2[0]-p1[0]

        return n_beta, eps
    
    @staticmethod
    def _get_alphas(p1, p2, p3, p4, cr):
        # points in model space, cross ratio from image space
        
        n1, eps1 = ChartBuilder._get_n_eps_params(p1, p2)
        n2, eps2 = ChartBuilder._get_n_eps_params(p3, p4)
        n3, eps3 = ChartBuilder._get_n_eps_params(p1, p3)
        n4, eps4 = ChartBuilder._get_n_eps_params(p2, p4)        
        
        # cant estimate alpha, because there is no information about alpha
        # if the same corners of different patches are considered
        if eps1 == eps2 == eps3 == eps4:
            return -1.0, -1.0
        
        
        if (eps1*eps2)-(eps3*eps4*cr) == 0:
            a = ((n3*n4*cr)-n1*n2)/((n1*eps2)+(n2*eps1)-(cr*((n3*eps4)+(n4*eps3))))
            return a, -1.0
        
        denom = (eps1*eps2)-(eps3*eps4*cr)
        
        s_1 = -((n1*eps2)+(n2*eps1)-(cr*((n3*eps4)+(n4*eps3))))/(2*denom)
        
        
        # value of s_2 inside sqrt can get negative if assumption for 
        # distances of corners does not hold
        s_2 = (s_1**2)-((n1*n2)-(n3*n4*cr))/denom
        # avoid sqrt of negative value
        if s_2 < 0:
            return -1.0, -1.0
        
        s_2 = s_2**(1/2)
        
        a_1 = s_1 + s_2 
        a_2 = s_1 - s_2 
        
        return a_1, a_2
