import cv2 as cv
import numpy as np

def bilateral_filter(img: np.ndarray, sigma_color: float, sigma_space: float) -> np.ndarray:
    """Applies a bilateral filter on a given image. See openCV documentation.

    Args:
        img (np.ndarray): An RGB image.
        sigma_color (float): Sigma_color parameter.
        sigma_space (float): Sigma_space parameter.

    Returns:
        np.ndarray: The bilateral filtered img.
    """
    original_image = img.copy()
    bilateral_filtered = cv.bilateralFilter(
        original_image, 5, sigma_color, sigma_space
    )

    return bilateral_filtered


def bgr2gray(img: np.ndarray) -> np.ndarray:
    """Transform an BGR img to gray. See openCV documentation.

    Args:
        img: An BGR image.

    Returns:
        np.ndarray: Grey transformed img.
    """
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def apply_threshold(gray_scale: np.ndarray, block_size:int, at_constant:int):
    """Transform gray scale image into binary image with adaptive threshold filter.

    Args:
        grey_scale (np.ndarray): 
        block_size (int): Mask size.
        at_constant (int): Constant.

    Returns:
        np.ndarray: A binary image.
    """
    return cv.adaptiveThreshold(
            gray_scale,
            255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY,
            block_size,
            at_constant,
        )
