from .Logic import *
from src.Utils.Image import Image

def preprocess(
    img:Image, 
    bf_sigma_color:float=50.0, 
    bf_sigma_space:float=50.0,
    at_block_size:int = 11,
    at_constant: float = 1.0
    ):
    """ Preprocessing of RGB input image. Bilateral filtering and conversion to grayscale and binary image are applied.

    Args:
        img (np.ndarray): Input image.
        bf_sigma_color (float, optional): Color parameter for bilateral 
        filtering. Defaults to 50.0.
        bf_sigma_space (float, optional): Space parameter for bilateral 
        filtering. Defaults to 50.0.
        at_block_size (int, optional): Block size of adaptive thresholding. 
        Defaults to 11.
        at_constant (float, optional): Constant parameter of adaptive thresholding. Defaults to 1.0.

    Returns:
        Image: Smoothed and binarized image.
    """
    smoothed_img = bilateral_filter(img.bgr, bf_sigma_color, bf_sigma_space)
    gray_img = bgr2gray(smoothed_img)

    bin_img = apply_threshold(gray_img, at_block_size, at_constant)
    img = Image(smoothed_img, bin_img)

    return img
    
    
    
