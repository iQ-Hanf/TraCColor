from pathlib import Path
import cv2 as cv
from argparse import ArgumentParser
import json
from skimage.draw import polygon
import numpy as np
#import matplotlib.pyplot as plt


def get_polygon_coords(corners:list)->list:
    """Get alle pixel coordinates of the polygon defined by the corner points.
    Can also return coordinates out of the image bounds.

    Args:
        corners (np.ndarray): Corner points of polygon in x,y format

    Returns:
        np.ndarray: Pixel coordinates in x,y format.
    """

    r = [corner[1] for corner in corners]
    c = [corner[0] for corner in corners]

    # corner points are assumed to have coordinates xy
    
    rr, cc = polygon(
        r = r,
        c = c
    )

    polygon_coords=np.stack([cc,rr], axis=1)
    # return coords as coordinates xy
    return polygon_coords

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


def get_rgb(patch, img, scale=1.0):
    patch_coords = get_polygon_coords(patch["corners"])
    patch_coords = clip_coords(patch_coords, img.shape)
    if len(patch_coords) < 1:
        print("Could not extract patch colors.")
        return None

    patch_vals = img[patch_coords[:,1], patch_coords[:,0]]
    rgb = np.mean(patch_vals, axis=0)[[2,1,0]]
    rgb = rgb / scale # used for RECommended Gehler dataset
    # because images are 8 bit and annotation is (0.0, 1.0)
    rgb = rgb.tolist()

    return rgb

def read_json(json_path):
    with open(json_path, "r") as json_file:
        data = json.load(json_file)
    return data

def write_json(json_path, data):
    with open(json_path, "w") as json_file:
        json.dump(data, json_file, indent=4)


def update_json(data, img, scale=1.0):
    data_new = []
    for cc in data:
        cc_new = cc.copy() 
        patches_new = []
        for patch in cc["patches"]:
            patch_new = patch.copy() 
            patch_new["rgb"] = get_rgb(patch, img, scale)
            patches_new.append(patch_new)
        cc_new["patches"] = patches_new
        data_new.append(cc_new) 
    return data_new

def main(json_dir, img_dir, out_dir, scale, draw_patches):

    img_extensions = [".png", ".tif", ".tiff", ".jpg", ".jpeg"]
    img_extensions += [extension.upper() for extension in img_extensions]
    
    out_dir.mkdir(exist_ok=True, parents=True)

    if draw_patches:
        drawn_dir = out_dir / "drawn"
        drawn_dir.mkdir(exist_ok=True, parents=True)
    
    for json_path in json_dir.glob("*.json"):
        
        img_exists = False
        for format in img_extensions:
            img_path = img_dir / (json_path.stem + format)
            if img_path.exists():
                img_exists = True
                break 
        if not img_exists:
            print(f"Could not find image for {json_path.name}")
            continue
        
        img_orig = cv.imread(img_path.as_posix(), cv.IMREAD_UNCHANGED)
        data = read_json(json_path)
        
        if draw_patches:
            drawn_img = np.copy(img_orig)
            #drawn_img = ((drawn_img/4096)*256).astype(np.uint8)
    
            for cc in data:
                drawn_img = draw_img(drawn_img, cc["patches"])
        
            drawn_path = drawn_dir / img_path.name
            cv.imwrite(drawn_path.as_posix(), drawn_img)
        
        data_new = update_json(data, img_orig, scale) 

        out_path = out_dir / json_path.name 
        write_json(out_path, data_new)
        

def draw_img(img, patches):
    for patch in patches:
        corners = np.array(patch["corners"])
        img = cv.polylines(
            img,
            corners.reshape(1,4,2).astype(int),
            isClosed=True,
            color=(255,0,255),
            thickness=3
        )
        center = np.mean(corners, axis=0) 
        img = cv.putText(
            img,
            str(patch["id"]),
            center.astype(int),
            fontFace = cv.FONT_HERSHEY_PLAIN,
            fontScale=0.5,
            thickness=2,
            color=(255,0,255)
        )
    return img

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-json_dir", type=Path)
    parser.add_argument("-img_dir", type=Path)
    parser.add_argument("-out_dir", type=Path)
    parser.add_argument("--scale", type=float, default=1.0, help="Use 255.0 for RECommneded Gehler dataset.")
    parser.add_argument("--draw_patches", action="store_true")

    args = parser.parse_args()
    main(
        json_dir = args.json_dir,
        img_dir = args.img_dir,
        out_dir = args.out_dir,
        scale = args.scale,
        draw_patches = args.draw_patches
    )
    
    
