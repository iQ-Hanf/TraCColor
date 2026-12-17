import numpy as np 
from skimage.draw import polygon
from pathlib import Path
import cv2 as cv
import skimage.color as skcolor

# CONSTANTS
IMG_SUFFIXES=[".png", ".jpg", ".jpeg", ".tif", ".tiff"]
IMG_SUFFIXES+=[suffix.upper() for suffix in IMG_SUFFIXES]

def glob_imgs(img_dir:Path, suffixes:list[str]=IMG_SUFFIXES)->list[Path]:
    """Glob all image paths in a directory depending on given suffixes.

    Args:
        img_dir (Path): Path to directory containing image files.
        suffixes (list[str], optional): File suffixes for considering images. Defaults to IMG_SUFFIXES.

    Returns:
        list[Path]: Sorted image paths.
    """

    img_paths = [file for suffix in suffixes \
                    for file in list(img_dir.glob("*"+suffix))]

    return sorted(img_paths)

def read_img(img_path: Path) -> np.ndarray:
    """Reads an image by a path. See openCV documentation.

    Args:
        img_path (Path): The image path.

    Returns:
        np.ndarray: Image at the given path in BGR format.
    """
    return cv.imread(img_path.as_posix())

def write_img(img_path:Path, img:np.ndarray):
    cv.imwrite(img_path, img)

def euclid_dist(a: np.ndarray, b: np.ndarray, axis:int=None) -> float:
    return np.linalg.norm((a - b), axis=axis)


def mean_cosine_sim(a: np.ndarray, b:np.ndarray):
    a = a.reshape(-1, a.shape[-1])
    b = b.reshape(-1, b.shape[-1])

    mean_cs = np.mean([cosine_sim(ai, bi) for ai, bi in zip(a,b)])
    return mean_cs

def cosine_sim(a: np.ndarray, b:np.ndarray, axis:int=None) -> float:
    if np.isnan(a).any():
        print("Treating nan in array a as similarity 0.0")
        print(a)
        return 0.0
    if np.isnan(b).any():
        print("Treating nan in array b as similarity 0.0")
        print(b)
        return 0.0

    # avoid zero-vectors in denominator
    if np.all(a==0.0):
        a = a + 1.0
    if np.all(b==0.0):
        b = b + 1.0

    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))

def entropy(samples, normalize=False):
    n_samples = len(samples)
    if n_samples < 2:
        return 0.0

    values, counts = np.unique(samples, return_counts=True)
    if len(values) < 2:
        return 0.0

    probs = counts / n_samples

    entr = np.sum(-probs * np.log2(probs))
    
    if normalize:
        entr = entr / np.log2(len(samples))
    return entr

# Color Constancy - Ebner 2006, S.89
M_xyz2rgb = np.array([ 
    [3.2410, -1.5374, -0.4986],
    [-0.9692, 1.8760, 0.0416],
    [0.0556, -0.2040, 1.0570]
])

M_rgb2xyz = np.array([
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505]
])

# xyz to linear rgb
def xyz2rgb(xyz):   
    return np.matmul(M_xyz2rgb, xyz)

def rgb2xyz(rgb):
    return np.matmul(M_rgb2xyz, rgb)

def srgb2lab(srgb, scale=1.0):
    #! note values should be in range 0.0 - 1.0 for skcolor
    return skcolor.rgb2lab(
        srgb/scale,
        illuminant="D65",
        observer="2",
        channel_axis=-1
    )

def lab2srgb(lab, scale=1.0):
    return skcolor.lab2rgb(
        lab,
        illuminant="D65",
        observer="2",
        channel_axis=-1
    )*scale


def srgb2lin(srgb):
    lin = np.where(srgb>0.04045, ((srgb+0.055)/1.055)**2.4, srgb/12.92)
    
    return lin

gamma_decode=srgb2lin

def lin2srgb(lin):
    srgb = np.where(lin>0.0031308, 1.055*lin**(1/2.4)-0.055, 12.92*lin)

    return srgb

gamma_encode=lin2srgb

def round_half_up(n, decimals=0):
    multiplier = 10**decimals
    return np.floor(n * multiplier + 0.5) / multiplier


def srgb2lin_int8(rgb):
    lin = rgb/255.0
    lin = gamma_decode(lin)    
    lin = round_half_up(lin*255.0).astype(np.uint8)
    return lin 

def lin2srgb_int8(lin):
    rgb = lin/255.0
    rgb = gamma_encode(rgb)    
    rgb = round_half_up(rgb*255.0).astype(np.uint8)
    return rgb 

#* from flashlib (GitHub)
#* https://gist.github.com/flashlib/e8261539915426866ae910d55a3f9959
#* last visited 2026-12-07
def order_points(pts):
    # sort the points based on their x-coordinates
    xSorted = pts[np.argsort(pts[:, 0]), :]

    # grab the left-most and right-most points from the sorted
    # x-roodinate points
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]

    # now, sort the left-most coordinates according to their
    # y-coordinates so we can grab the top-left and bottom-left
    # points, respectively
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost

    # if use Euclidean distance, it will run in error when the object
    # is trapezoid. So we should use the same simple y-coordinates order method.

    # now, sort the right-most coordinates according to their
    # y-coordinates so we can grab the top-right and bottom-right
    # points, respectively
    rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
    (tr, br) = rightMost

    # return the coordinates in top-left, top-right,
    # bottom-right, and bottom-left order

    return np.array([tl, tr, br, bl], dtype=pts.dtype)

def get_polygon_coords(corners:np.ndarray)->np.ndarray:
    """Get alle pixel coordinates of the polygon defined by the corner points.
    Can also return coordinates out of the image bounds.

    Args:
        corners (np.ndarray): Corner points of polygon in x,y format

    Returns:
        np.ndarray: Pixel coordinates in x,y format.
    """

    # corner points are assumed to have coordinates xy
    
    rr, cc = polygon(
        r = corners[:,1],
        c = corners[:,0]
    )
    
    polygon_coords=np.stack([cc,rr], axis=1)
    # return coords as coordinates xy
    return polygon_coords

def draw_polygon(
        img:np.ndarray, 
        pts:np.ndarray, 
        fill_value:bool|int|float=1, 
        clip_coords:bool=False
    )->np.ndarray:
    """Draws polygon in image.

    Args:
        img (np.ndarray): Image to draw polygon into.
        pts (np.ndarray): Corner points of polygon.
        fill_value (bool | int | float, optional): Fill value / color of polygon. 
        Should have same datatype as img. Defaults to 1.
        clip_coords (bool, optional): Ignore coordinates outside of image bounds. Defaults to False.

    Returns:
        np.ndarray: Image with drawn polygon.
    """

    poly_coords = get_polygon_coords(pts)
    
    # remove every pixel that is outside the image size
    if clip_coords:
        x_coords = poly_coords[...,0] 
        mask_x = (x_coords>=0)&(x_coords<img.shape[1])
        y_coords = poly_coords[...,1]
        mask_y = (y_coords>=0)&(y_coords<img.shape[0])
        mask = mask_x&mask_y
        
        poly_coords = poly_coords[mask]
    
    img[poly_coords[:,1], poly_coords[:,0]] = fill_value
    
    return img


def clip_coords(coords:np.ndarray, shape:tuple[int]):
    """ Removes every pixel coordinate outside of image bounds.

    Args:
        coords (np.ndarray): Pixel coordinates of a object.
        shape (tuple[int]): Image shape.

    Returns:
        np.ndarray: Pixel coordinates that are inside image bounds.
    """

    x_coords = coords[...,0] 
    mask_x = (x_coords>=0)&(x_coords<shape[1])
    y_coords = coords[...,1]
    mask_y = (y_coords>=0)&(y_coords<shape[0])
    mask = mask_x&mask_y
        
    return coords[mask]

