import numpy as np
import cv2 as cv
import src.Utils.Utils as U
class Image:
    def __init__(self, bgr_img:np.ndarray, bin_img:np.ndarray=None, name:str=None):
        """Wrapper for accessing converted images in different color spaces as properties.

        Args:
            bgr_img (np.ndarray): BGR image.
            bin_img (np.ndarray): Binarized image.
        """
        self.__name=name
        self.__bgr_img = bgr_img
        self.__bin_img = bin_img
        self.__label_img = np.zeros(self.__bgr_img.shape[:2], dtype=np.uint8)

        self._intermediate_results = {}
    
    @property 
    def shape(self):
        return self.__bgr_img.shape
    
    @property 
    def size(self):
        return self.__bgr_img.shape[:2]
    
    @property
    def bgr(self):
        return self.__bgr_img

    @property
    def rgb(self):
        return cv.cvtColor(self.__bgr_img, cv.COLOR_BGR2RGB)
    
    @property
    def lab(self):
        return U.srgb2lab(self.rgb, scale=255.0)

    @property
    def hsv(self):
        return cv.cvtColor(self.__bgr_img, cv.COLOR_BGR2HSV)

    @property
    def gray(self):
        return cv.cvtColor(self.__bgr_img, cv.COLOR_BGR2GRAY)
    
    @property
    def bin(self):
        # returns int8 array 
        return self.__bin_img
    
    @bin.setter
    def bin(self, bin_img):
        self.__bin_img = bin_img

    @property
    def mask(self):
        # returns binary array
        return self.__bin_img > 0

    @property
    def label(self):
        return self.__label_img
    
    @label.setter
    def label(self, label_img):
        self.__label_img = label_img
    
    @property
    def name(self):
        return self.__name

    @name.setter
    def name(self, img_name):
        self.__name = img_name
    
    
    def add_intermediate(self, img, name):
        self._intermediate_results[name] = img

    def iter_intermediates(self):
        for name, img in self._intermediate_results.items():
            yield img, name



