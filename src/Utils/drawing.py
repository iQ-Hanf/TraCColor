from pathlib import Path
import json
import cv2 as cv
import numpy as np
from argparse import ArgumentParser

import src.Utils.Utils as U #glob_imgs, read_img, write_img

# new tableau colors
# https://www.tableau.com/blog/colors-upgrade-tableau-10-56782
COLORS_TAB10 = {
    "blue": (164, 120, 87),
    "orange": (68, 148, 228),
    "red": (93, 97, 209),
    "teal": (178, 182, 133),
    "green": (88, 159, 106),
    "yellow": (96, 202, 231),
    "purple":(159, 124, 168),
    "pink": (169, 162, 241),
    "brown": (98, 118, 150),
    "grey": (172, 176, 184),
}

COLORS = {
    "blue": (255,0,0),
    "green": (0,255,0),
    "red": (0,0,255),
    "yellow": (0,255,255),
    "orange": (0, 127, 255),
    "magenta": (255,0,255),
    "cyan": (255,255,0)
}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "-img_dir", dest="img_dir", type=Path
    )
    parser.add_argument(
        "-json_dir", dest="json_dir", type=Path
    )
    parser.add_argument(
        "-out_dir", dest="out_dir", type=Path
    )
    
    args = parser.parse_args()
    return args



def parse_json(json_path:Path):
    with open(json_path, "r") as json_file:
        colorcheckers = json.load(json_file)
        
    return colorcheckers

class Drawer():
    
    def __init__(self, img):
        self._img = np.copy(img)
    
    @property 
    def img(self):
        return self._img
    
    def _draw_polys(self, polys, color, thickness):
        self._img = cv.polylines(
            self._img,
            polys,
            isClosed=True,
            color=color,
            thickness=thickness
        )
        
    def _draw_circles(self, pts, color, size):
        for pt in pts:
            self._img = cv.circle(
                self._img,
                center=pt,
                color=color,
                radius=size,
                thickness=size
            )
    def _center_text(self, pos, text, font, scale, thickness):
        text_size, _ = cv.getTextSize(
            text, 
            font, 
            scale, 
            thickness
        )

        w_text, h_text = text_size
        xc = pos[0] - w_text // 2
        yc = pos[1] + h_text // 2

        return (xc, yc)

    def _draw_text(self, pos, text, color, scale, thickness, center_text=True):
        font = cv.FONT_HERSHEY_SIMPLEX
        
        
        if center_text:
            pos = self._center_text(pos, text, font, scale, thickness)

        cv.putText(
            self._img,
            text=text,
            org=pos,
            fontFace=font,
            fontScale=scale,
            color=color,
            thickness=thickness,
            lineType=cv.LINE_AA
        )

    
    @staticmethod
    def _to_int_points(points):
        return (np.vectorize(U.round_half_up)(points)).astype(int)
    
    def draw_bboxes(self, bboxes, color=(0,255,0), thickness=10):
        bboxes = np.array(bboxes)
        if len(bboxes.shape) == 2:
            bboxes = bboxes.reshape(1,-1,2)
        
        bboxes = Drawer._to_int_points(bboxes)
        self._draw_polys(bboxes, color=color, thickness=thickness)

    def draw_points(self, points:list[tuple[int]], color:tuple[int]=(255,0,255), size:int=2):
        points = np.array(points)
        if len(points.shape) == 2:
            points.reshape(1,-1,2)
            
        points = Drawer._to_int_points(points)
        self._draw_circles(
            points, 
            color=color, 
            size=2
        )

    def draw_texts(self, poss, texts, color=(255,255,255), scale=0.5, thickness=2, center_text=False):
        poss = np.array(poss)
        poss = self._to_int_points(poss)
        if len(poss.shape) < 2:
            poss = [poss]
        
        text_is_list = isinstance(texts, list)
        if text_is_list:
            assert len(poss) == len(texts)
            
        for i,p in enumerate(poss):
            t = texts[i] if text_is_list else texts
            t = str(t)

            self._draw_text(
                pos=p,
                text=t,
                color=color,
                scale=scale,
                thickness=thickness,
                center_text=center_text
            ) 


def draw_json_data(img:np.ndarray, data:list):
    drawer = Drawer(img)
    for cc in data:
        corners = cc["chart"]["corners"]
        bbox = cc["chart"]["bounding_box"]
        
        drawer.draw_bboxes(bbox, color=COLORS["green"], thickness=5)
        drawer.draw_bboxes(corners, color=COLORS["orange"], thickness=5)
        
        if "patches" in cc and len(cc["patches"])>0:
            if "corners" in cc["patches"][0]:
                patches = [patch["corners"] for patch in cc["patches"]]
                drawer.draw_bboxes(patches, color=COLORS["yellow"], thickness=3)

            if "center" in cc["patches"][0]:
                centers = [patch["center"] for patch in cc["patches"]]
                drawer.draw_points(centers, color=COLORS["yellow"])
    
    return drawer.img


def main(img_dir:Path, json_dir:Path, out_dir:Path):
    img_paths = U.glob_imgs(img_dir)
    assert len(img_paths)> 0, f"Could not find images in directory {img_dir.as_posix()}"
    
    out_dir.mkdir(exist_ok=True, parents=True)
    for img_path in img_paths:
        
        json_path = json_dir / (img_path.stem + ".json")
        if not json_path.exists():
            print("could not find JSON")
            print(json_path.as_posix())
            continue
        
        data = parse_json(json_path)
        img = U.read_img(img_path)
        img = draw_json_data(img, data)
        
        out_path = out_dir/img_path.name
        
        U.write_img(out_path, img)
        
if __name__ == "__main__":
    args = parse_args()
    main(
        img_dir = args.img_dir,
        json_dir = args.json_dir,
        out_dir = args.out_dir
    )