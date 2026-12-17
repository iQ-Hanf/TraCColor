import src.Utils.Utils as U
import src.Utils.Image as I
import src.Utils.ColorChart as CC

import cv2 as cv
import numpy as np
from warnings import warn

class QuadSegmentor():

    def __init__(
        self, 
        img:I.Image, 
        area_interval:tuple[float, float],
        circularity_interval:tuple[float, float],
        convexity_interval:tuple[float, float]
    ):
        self._img = img
        self._bin_img = img.bin
        self._label_img = np.zeros(img.shape[:2], dtype=int)
        self._labels = np.array([])
        self._contours = []
        self._corners = []

        self.area_interval = area_interval
        self.circularity_interval = circularity_interval
        self.convexity_interval = convexity_interval 

    @staticmethod
    def _get_filter_mask(values, interval):
        filter_mask = (values < interval[0])|(values > interval[1])
        return filter_mask

    def _apply_filter(self, filter):
        # remove contours
        if len(self._contours) > 0:
            contour_filter = filter[self._labels>0]
            filtered_ids = np.argwhere(~contour_filter).flatten()
            filtered_contours =  [self._contours[i] for i in filtered_ids]
            self._contours = filtered_contours
            # remove corners
            if len(self._corners)>0:
                
                filtered_corners = [self._corners[i] for i in filtered_ids]
                self._corners = filtered_corners

        # remove labels
        self._labels[filter] = 0 
        # remove componets from label image
        self._label_img = self._labels[self._label_img]
        # remove components from bin image
        self._bin_img[self._label_img<1] = 0

    def segment_quads(self): 
        # 1. filter for area
        self._filter_areas()
        # 2. filter for contours of inner objects
        self._filter_contours()
        # 3. filter for convexity and circularity
        self._filter_features()

        if len(self._contours) < 1:
            self._img.corner_img = self._bin_img.copy()
            #! TODO set all images to zero
            print("Couldnt find any contour")
            return []
        # 4. filter for corner approximation
        self._filter_corners()

        # build quadrilaterals
        quadrilaterals = self._build_quads()

        return quadrilaterals

    def _filter_areas(self):
        n_labels, label_img, stats, centroids = find_connected_components(
            self._img.bin,
            neighbourContext=8
        )

        # set labels
        self._labels = np.arange(0, n_labels)
        # set label_img 
        self._label_img = label_img

        # filter connected components on area sizes
        areas = stats[0:, cv.CC_STAT_AREA]
        area_filter = self._get_filter_mask(areas, self.area_interval)

        self._apply_filter(area_filter)

    def _filter_contours(self):
        contours, hierarchy = find_contours(self._bin_img)

        # ture if conotour is outer contour of a inner object
        mask_inner_objects = np.ones(len(contours), dtype=bool)

        queue = []

        def check_contour(c_id:int, is_inner:bool):
            nonlocal mask_inner_objects, queue

            # get hierarchy of current contour
            (next, prev, child, parent) = hierarchy[c_id]
            
            if is_inner:
                # mask every inner contour as false
                mask_inner_objects[c_id] = False

                # if inner contour also has child
                # mask parent as false because it has another inner object
                if child != -1:
                    mask_inner_objects[parent] = False
            
            # check child
            if child != -1:
                queue.append((child, (not is_inner)))
            
            # check next sibling
            if next != -1:
                queue.append((next, is_inner))
                
        first_elem = np.argwhere(
            (hierarchy[:,3] == -1)&(hierarchy[:,1]==-1)
        ) # no parent and no previous sibling
        
        # start queue with first contour
        queue.append((first_elem.item(), False))
        while len(queue) > 0:
            check_contour(*queue.pop())

        contours_filtered = []
        labels_filtered = []

        for i in np.argwhere(mask_inner_objects):
            contour= contours[i.item()]
            contours_filtered.append(contour)
            # get label of contour from label img
            labels_filtered.append(
                self._label_img[contour[0,0,1], contour[0,0,0]]
            )
        labels_filtered = np.array(labels_filtered)
        
        #* sort contours on their labels
        sort_ids= np.argsort(labels_filtered) 
        contours_sorted = [contours_filtered[i] for i in sort_ids] 

        contour_filter = np.ones(self._labels.shape, dtype=bool)
        contour_filter[labels_filtered] = False 
        
        self._apply_filter(contour_filter)
        self._contours = contours_sorted
    
    def _filter_features(self):
        # properties:
        # 0 area of filled contour
        # 1 area of convex hull of contour
        # 2 perimeter of contour
        props = np.array(
            [contour_properties(cnt) for cnt in self._contours]
        )

        # features
        convexities = convexity(area=props[:,0], area_convex=props[:,1])
        circularities = circularity(area=props[:,0], perimeter=props[:,2])

        convexity_filter = self._get_filter_mask(
            convexities, 
            self.convexity_interval
        )

        circularity_filter = self._get_filter_mask(
            circularities, 
            self.circularity_interval
            )

        # feature filter in size of n_contours
        combined_filter = convexity_filter | circularity_filter 

        label_ids = self._labels[self._labels>0]

        # labels to filter
        filter_ids = label_ids[combined_filter]

        # reshape filter to size of labels array
        feature_filter = np.zeros(shape=self._labels.shape, dtype=bool)
        feature_filter[filter_ids] = True

        self._apply_filter(feature_filter)

    def _filter_corners(self):
        corner_approxes = [approx_contour(contour) \
                for contour in self._contours
        ]

        corners_filter = np.array([len(corners)!=4 for corners in corner_approxes])

        # create new label array with only zero entries
        labels_filter = np.zeros(self._labels.shape, dtype=bool)
        # labels of contours which can not be approximated by 4 points
        labels = self._labels[self._labels>0]

        label_ids = labels[corners_filter]

        labels_filter[label_ids] = 1

        self._apply_filter(labels_filter)
        corners = [corner_approxes[i.item()] for i in np.argwhere(~corners_filter)]
        self._corners = corners

    def _build_quads(self):
        if len(self._corners) < 1:
            warn("Could not find any quadrilateral.")

        quads = [
            CC.Quadrilateral(label, quad_corners) for label, quad_corners \
            in enumerate(self._corners, 1)
        ]

        label_img = np.zeros_like(self._label_img)

        for quad in quads:
            label_img = U.draw_polygon(
                img=label_img,
                pts=quad.corners, 
                fill_value=quad.label,
                clip_coords = True
            )
        # update labels from 1 to n_quads 
        self._labels[self._labels>0] = np.arange(1,len(quads)+1)
        # update label image to drawn polygons
        self._label_img = label_img

        bin_img = np.zeros_like(self._bin_img)
        bin_img[label_img>0] = 255
        self._bin_img = bin_img

        self._img.label = self._label_img
        self._img.bin = self._bin_img

        return quads
    
    def _rearange_labels(self):
        labels_mask = self._labels > 0
        n_labels = np.sum(labels_mask)
        
        self._labels[labels_mask] = np.arange(1, n_labels+1)
        self._label_img = self._labels[self._label_img]




def find_connected_components(img, neighbourContext: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Logic wrapper for openCV component detection.

    Args:
        img (np.ndarray): Binary image.
        neighbourContext (int): Integer representing the chosen connectivity.  

    Returns:
        (int, np.ndarray, np.ndarray, np.ndarray): Returns amount of labels, labels, stats and centroids. See openCV documentation. 
    """
    return cv.connectedComponentsWithStats(img,neighbourContext)   

def find_contours(img:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logic wrapper for openCV contour detection.
    
    Args:
        img (np.ndarray): Binary or labeled image.

    Returns:
        (np.ndarry, list): Returns contours and hierarchy. See openCV documentation.
    """
    contours, hierarchy = cv.findContours(img, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)

    return contours, hierarchy[0]

def approx_contour(contour):
    eps = 8.0
    return cv.approxPolyDP(contour, epsilon=eps, closed=True)


def contour_properties(contour):
    area = cv.contourArea(contour)
    area_convex = cv.contourArea(cv.convexHull(contour))
    perimeter = cv.arcLength(contour, True)

    return (area, area_convex, perimeter)

def convexity(area, area_convex):
    zero_div_mask = (area_convex == 0.0)
    area_convex[zero_div_mask] = 1.0
    convs = area/area_convex
    convs[zero_div_mask] = 0.0
    return convs

def circularity(area, perimeter):
    zero_div_mask = (perimeter == 0.0)
    perimeter[zero_div_mask] = 1.0
    circs = (4*np.pi*area)/(perimeter**2)
    circs[zero_div_mask] = 0.0

    return (4*np.pi*area)/(perimeter**2)
