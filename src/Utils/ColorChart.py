import numpy as np
import cv2 as cv
import json

from . import Utils as U
from . import drawing as D

### Quadrilateral ###
class Quadrilateral:
    def __init__(self, label: int, corners: list=None, center: list=None):
        
        self.label = label
        self.corners = None
        self.area = None 
        self.center = center
        if corners is not None:
            self.corners = self._sort_corners(corners)
            pixels_xy = self.coords
            self.area = len(pixels_xy)
            # estimate center as mean of pixels
            if self.center is None:
                self.center = np.mean(pixels_xy, axis=0)

    @staticmethod
    def _sort_corners(corners):
        if isinstance(corners, list):
            corners = np.array(corners)
            
        corners = corners.squeeze().astype(float)
        return U.order_points(corners)

    @property
    def coords(self):
        return U.get_polygon_coords(self.corners)

    @property
    def idx_img(self):
        coords = self.coords 
        return coords[:,1], coords[:,0]


    @property
    def c2tl(self):
        return self.corners[0] -self.center


    @property
    def c2tr(self):
        return self.corners[1] -self.center
    

    @property
    def c2br(self):
        return self.corners[2] -self.center
    

    @property
    def c2bl(self):
        return self.corners[3] -self.center

### Patch ###
class Patch(Quadrilateral):
    def __init__(self,
        label : int,
        corners : np.ndarray,
        cc,
        center : np.ndarray = None,
        rgb:np.ndarray = None,
        lab:np.ndarray = None
    ):
        super().__init__(label, corners, center)
        self._cc = cc
        self._rgb = rgb
        self._lab = lab
    
    @property
    def cc(self):
        return self._cc

    @cc.setter
    def cc(self, cc):
        self._cc = cc

    @property 
    def rgb(self):
        if self._rgb is None:
            if self._lab is not None:
                #! scales to range (0, 255)
                return U.lab2srgb(self._lab, scale=255.0)
            return None
        return self._rgb
    
    @rgb.setter
    def rgb(self, value):
        self._rgb = value 
    
    @property 
    def lab(self):
        if self._lab is None:
            if self._rgb is not None:
                #! scales from range (0, 255)
                return U.srgb2lab(self._rgb, scale=255.0)
            return None
        return self._lab
    
    @lab.setter
    def lab(self, value):
        self._lab = value 


    def to_dict(self):
        data = {
            "id": self.label,
            "corners":self.corners,
            "center":self.center,
            "rgb": self.rgb
        }
        return data

### Grid ###
class Grid:
    def __init__(self, label:int=None, shape:tuple[int, int]=None):
        self._grid:list[list[Quadrilateral]] = [[None]]
        self.label = label
        self._x_offset = 0
        self._y_offset = 0
        
        if shape is not None:
            self._init_grid(shape)
    
    def _init_grid(self, shape):
        grid = [
            [None for _ in range(shape[0])]
                for _ in range(shape[1])
        ] 
        self._grid = grid

    @property
    def shape(self):
        return (len(self._grid[0]), len(self._grid))
    
    @property
    def limits_x(self):
        # min and max x coordinate in grid 
        return (-self._x_offset, self.shape[0]-1-self._x_offset) 

    @property
    def limits_y(self):
        # min and max y coordinate in grid 
        return (-self._y_offset, self.shape[1]-1-self._y_offset) 
    
    @property
    def limits(self):
        return (self.limits_x, self.limits_y)
    
    @property
    def mask(self):
        mask = np.zeros(self.shape, dtype=bool)
        for i,j in self._traverse_grid():
            if self._grid[j][i] is not None:
                mask[i,j] = True 
        return mask
    
    def _check_valid_tuple(self, xy):
        if not isinstance(xy, tuple) or len(xy) != 2:
            raise TypeError("Grid indices must be a tuple of two integers (x, y).")

        x,y = xy
        
        if not isinstance(x, int) or not isinstance(y, int):
            raise TypeError("Grid indices must be integers.")
        
        return x,y
    
    def _extend_grid(self,x,y):
        # extends grid if coordinate (x,y) is out of bounds
        # x is col, y is row
        
        # add col on left side
        if x<self.limits_x[0]:
            # update every row
            n_new_cols = self.limits_x[0]-x
            for j, row in enumerate(self._grid):
                ext_row = [None for _ in range(n_new_cols)]+row
                self._grid[j] = ext_row 
            # update x_offset    
            self._x_offset = -x
        
        # add new col on right side
        if x>self.limits_x[1]:
            # number of new cols
            n_new_cols = x-self.limits_x[1]
            # update every row
            for j, row in enumerate(self._grid):
                ext_row = row + [None for _ in range(n_new_cols)]
                self._grid[j] = ext_row
        
        # add new rows on top side    
        if y < self.limits_y[0]:
            # add new rows
            n_new_rows = self.limits_y[0]-y
            new_rows = [
                [None for _ in range(self.shape[0])] 
                for _ in range(n_new_rows)
            ]
            self._grid = new_rows + self._grid
            # update y_offset    
            self._y_offset = -y
        
        # add new rows on down side
        if y > self.limits_y[1]:  
            # add new rows
            n_new_rows = y-self.limits_y[1]
            new_rows = [
                [None for _ in range(self.shape[0])] 
                for _ in range(n_new_rows)
            ]
            self._grid = self._grid + new_rows
            # no new offset

    def _coords2grid_idx(self, x,y):
        return x+self._x_offset, y+self._y_offset
    
    def _grid_idx2coords(self, x,y):
        return x-self._x_offset, y-self._y_offset

    def __getitem__(self,xy):
        
        x,y = self._check_valid_tuple(xy)
                
        if not self.coords_inside_limits(x=x, y=y):
            raise IndexError(f"Grid coordinates {x}, {y} are out of bounds for grid with limits {self.limits_x}, {self.limits_y}")
        
        i, j = self._coords2grid_idx(x,y)

        return self._grid[j][i]
    
    def __setitem__(self,xy, value):
        x,y = self._check_valid_tuple(xy)
        
        if not self.coords_inside_limits(x=x, y=y):
            self._extend_grid(x,y)
        
        i, j = self._coords2grid_idx(x,y)
        
        self._grid[j][i] = value
    
    def coords_inside_limits(self, x=None,y=None):
        if x is not None:
            if not (self.limits_x[0]<=x<=self.limits_x[1]):
                return False
        # x is either None or inside limits 
        if y is not None:
            if not (self.limits_y[0]<=y<=self.limits_y[1]):
                return False
        # y is either None or inside limits 
        return True
    
    def _traverse_grid(self):
        for j in range(self.shape[1]):
            for i in range(self.shape[0]):
                yield i,j
    
    def iter_grid(self):
        for j in range(self.limits_y[0], self.limits_y[1]+1,1):
            for i in range(self.limits_x[0], self.limits_x[1]+1,1):
                yield i,j
    
    def to_list(self, return_empty=False): 
        return [self._grid[j][i] for i,j in self._traverse_grid() if ((self._grid[j][i] is not None) or return_empty)]
    
    def get_item_poss(self):
        """Collect all positions of Patch in a given colorchart as points. 

        Returns:
            np.array: Array of all positions of Patch in colorchart.
        """
        item_positions = []

        for i,j in self._traverse_grid():
            item = self._grid[j][i]
            if item is not None:
                x,y = self._grid_idx2coords(i,j)
                item_positions.append((x,y))
        return item_positions

### Color Chart ###
class ColorChart(Grid):
    def __init__(self, label=None, homography=None, alpha=None, shape=None, corners=None, bounding_box=None, patches:list=None, name:str=None):
        super().__init__(label=label, shape=shape)
        
        self._homography = homography
        self._alpha = alpha
        self._alpha_half = None if self.alpha is None else alpha/2.0
        
        self._corners = corners 
        self._corners_set = corners is not None
        self._bounding_box = bounding_box
        self._bounding_box_set = bounding_box is not None

        self.name = name
    
    @property
    def alpha(self):
        return self._alpha

    @property
    def a(self):
        return self._alpha_half

    @property
    def H(self):
        return self._homography

    @property
    def corners(self):
        # if corners were set, return them
        if self._corners_set:
            return self._corners 

        # otherwise try to project them
        corners = [
            [self.limits_x[0]-self.a, self.limits_y[0]-self.a], # UL
            [self.limits_x[1]+self.a, self.limits_y[0]-self.a], # UR
            [self.limits_x[1]+self.a, self.limits_y[1]+self.a], # LR
            [self.limits_x[0]-self.a, self.limits_y[1]+self.a], # LL
        ]  
        corners_img = project_points(corners, self.H)
        corners_img = U.round_half_up(corners_img).astype(int)
        
        return corners_img
    
    @corners.setter
    def corners(self, values):
        self._corners = values
        self._corners_set = values is not None
    
    
    @property
    def bounding_box(self):
        # if bounding box is set, return it
        if self._bounding_box_set:
            return self._bounding_box 
        
        # otherwise try to draw it from corners
        corners = self.corners 
        xs = corners[...,0]
        ys = corners[...,1]
        x_min = np.min(xs)
        y_min = np.min(ys)
        x_max = np.max(xs)
        y_max = np.max(ys)
        
        bbox = np.array([
            [x_min, y_min], # UL
            [x_max, y_min], # UR
            [x_max, y_max], # LR
            [x_min, y_max] # LL
        ])
        return bbox

    @bounding_box.setter 
    def bounding_box(self, values):
        self._bounding_box = values
        self._bounding_box_set = values is not None

    # overrides parent method
    def __setitem__(self,xy, patch:Patch):
        x,y = self._check_valid_tuple(xy)
        
        if not self.coords_inside_limits(x=x, y=y):
            self._extend_grid(x,y)
        
        i, j = self._coords2grid_idx(x,y)
        
        patch.cc = self
        self._grid[j][i] = patch

    def set_homography(self, homography:np.ndarray):
        """Set the homography for the colorchart.

        Args:
            homography (np.ndarray): A homography matrix for the current colorchart.
        """
        self._homography = homography


    def fill_missing(self):
        assert self.H is not None 
        assert self.alpha is not None 

        for x,y in self.iter_grid():
            i, j = self._coords2grid_idx(x,y)
            if self._grid[j][i] == None:
                # shape (columns, rows)
                label = (j*self.shape[0] + i)+1
                corners = self.project_corners(x,y)
                center = project_points((x,y), self.H)
                patch = Patch(
                    label=label,
                    corners=corners,
                    center=center,
                    cc=self
                )
                self._grid[j][i] = patch 


    def get_all_patches(self) -> list[Patch]:
        # TODO
        """Get all Patch in the colorchart.

        Returns:
            list(Patch): A list of all Patch in the colorchart.
        """
        patches = []
        x_coords = []
        y_coords = []

        for i,j in self._traverse_grid():
            patch = self._grid[j][i]

            if isinstance(patch,Patch):
                x,y = self._grid_idx2coords(i,j)
                x_coords.append(x)
                y_coords.append(y)
                patches.append(patch)
        
        return patches, x_coords, y_coords

    def project_corners(self, x:int, y:int, d=None):
        if d is None:
            d = self.a
        
        center_trans = center2corner_translation(d)
        
        corners_xy = np.array([x,y], dtype=float)+center_trans
        corners_img = project_points(corners_xy, self.H)

        return corners_img
    

    def to_dict(self):
        data = {
            "id": self.label,
            "name": self.name,
            "homography": self.H,
            "alpha": self.alpha, 
            "chart": {
                "rows": self.shape[1],
                "columns": self.shape[0],
                "corners": self.corners,
                "bounding_box": self.bounding_box
                
            },
            "patches": []
        }
        for i,j in self.iter_grid():
            patch_data = {
                "row": j,
                "column": i,
            }
            patch_data = patch_data | self[i,j].to_dict()
            data["patches"].append(patch_data)
        
        return data

    def draw_to_img(self, img):
        drawer = D.Drawer(img)
        drawer.draw_bboxes(
            [self.corners], 
            color=(0,180,0), 
            thickness=5
        )
        drawer.draw_bboxes(
            [patch.corners for patch in self.to_list()],
            color=(0,255,0),
            thickness=3
        )

        drawer.draw_texts(
            poss=[patch.center for patch in self.to_list()],
            texts=[patch.label for patch in self.to_list()],
            color=(240,0, 240),
            scale=0.5,
            thickness=1,
            center_text=True
        )

        if self.name is not None:
            drawer.draw_texts(
                poss = [self.corners[0]-10],
                texts=self.name,
                color=(240,0,240),
                scale=0.5,
                thickness=1,
                center_text=False
            )

        return drawer.img


def project_points(points, H):
    if not isinstance(points, np.ndarray):
        points = np.array(points, dtype=float)
    
    orig_shape = points.shape
    
    assert orig_shape[-1] == 2
    
    points= points.reshape(-1,1,2)
    projected_points = cv.perspectiveTransform(
        src=points,
        m=H
    )
    projected_points = projected_points.reshape(orig_shape)
    return projected_points


def center2corner_translation(a):
    center_translation = np.array([
        [-a,-a], # TL 
        [ a,-a], # TR
        [ a, a], # BR
        [-a, a], # BL                   
    ])

    return center_translation

def get_patch_mask(corners, shape, clip_coords=False):
            mask = np.zeros(shape[:2], dtype=bool)
            mask = U.draw_polygon(
                img=mask, 
                pts=corners, 
                fill_value=True,
                clip_coords=clip_coords
            )
                
            return mask

def dict2color_chart(data):
    def get_default_val(d, key, default=None):
        try:
            val = d[key]
        except KeyError:
            val = None
        return val
    
    # read label
    label = get_default_val(data, "id", None)
    # read homography (if exists)
    homography = get_default_val(data, "homography", None) # can be None
    # read alpha (if exists)
    alpha = get_default_val(data, "alpha", None)
        
    rows, cols = data["chart"]["rows"], data["chart"]["columns"]

    corners = get_default_val(data["chart"], "corners", None)
    corners = np.array(corners) if corners is not None else None

    bounding_box = get_default_val(data["chart"], "bounding_box", None)
    bounding_box = np.array(bounding_box) if bounding_box is not None else None


    
    name = get_default_val(data, "name", None)
    # build color chart
    cc = ColorChart(
        label=label,
        homography=homography,
        alpha = alpha,
        shape=(cols, rows),
        corners=corners,
        bounding_box=bounding_box,
        name=name
    )
    # fill with patches
    if "patches" in data:
        for i,patch_dict in enumerate(data["patches"]):
            rgb = get_default_val(patch_dict, "rgb")
            rgb = np.array(rgb) if rgb is not None else None

            lab = get_default_val(patch_dict, "lab")
            lab = np.array(lab) if lab is not None else None
            
            patch = Patch(
                label=patch_dict["id"],
                corners = get_default_val(patch_dict, "corners", None),
                cc=cc,
                rgb=rgb,
                lab=lab
            )

            if ("row" in patch_dict) and ("col" in patch_dict):
                row = patch_dict["column"]
                col = patch_dict["row"]
            else:
                row = i // cols
                col = i % cols
                
            cc[col, row] = patch
        
    return cc

def read_ccm(ccm_path):
    with open(ccm_path, "r") as ccm_file:
        data = json.load(ccm_file)
    
    ccm = dict2color_chart(data)
    return ccm