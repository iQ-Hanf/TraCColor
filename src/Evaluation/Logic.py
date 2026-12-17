import numpy as np
from pathlib import Path
import pandas as pd
from argparse import ArgumentParser
import json
import cv2 as cv
#import matplotlib.pyplot as plt

from .performance_measures import Judge, measure_precision, measure_recall, measure_f1
from src.Utils.Utils import *
from src.Utils.ColorChart import dict2color_chart

parser = ArgumentParser()
parser.add_argument("--prediction_directory", "-pred_dir", type=Path)
parser.add_argument("--annotation_directory", "-anno_dir", type=Path)
parser.add_argument("--image_directory", "-img_dir", type=Path, default=None)
parser.add_argument("--output_directory", "-out_dir", type=Path, default=None)
parser.add_argument("--exclude_ccs", type=str, nargs="*", required=False, default=None)
parser.add_argument("--eval_corners", action="store_true", help=" If activated IoU evauation is based on corners of colorcharts else on bounding box.")
parser.add_argument("--eval_colors", action="store_true", help="If activated evaluates the color similarities of the patches otherwise the IoU of the colorcharts.")

class Evaluater:
    IMG_TYPES = [".jpg", ".jpeg", ".tif", ".tiff", ".png"] 
    IMG_TYPES += [img_type.upper() for img_type in IMG_TYPES]
    def __init__(
        self,
        pred_dir: Path,
        anno_dir: Path,
        img_dir: Path = None,
        out_dir: Path = None,
        thresholds: list[float] = [0.5, 0.75, 0.9, 0.95],
        draw_threshold:float = 0.5,
        exclude_ccs: list[str] = None,
        eval_corners:bool = False
    ):
        """ Dataset evaluation.

        Args:
            pred_dir (Path): Path to predictions as JSON files.
            anno_dir (Path): Path to annotations as JSON files
            thresholds (list[float], optional): List of IOU thresholds for 
            considering prediction as TP. Defaults to [0.5, 0.75, 0.9, 0.95].
            img_dir (Path, optional): Path to images for drawing TP (green),
            FP (red), FN (blue). Defaults to None.
            out_dir (Path, optional): Path to save evaluation results. 
            Defaults to None.
        """
        
        self.pred_dir = pred_dir
        self.anno_dir = anno_dir
        self.thresholds = thresholds
        self.draw_threshold = draw_threshold
        self.eval_corners = eval_corners

        # draw results if img_dir is given
        self.draw_imgs = img_dir is not None
        if self.draw_imgs:
            self.img_dir = img_dir
            self.img_paths = []

        # save results if out_dir is given
        self.write_results = out_dir is not None
        if self.write_results:
            self.out_dir = out_dir
            self.out_dir.mkdir(exist_ok=True, parents=True)
            if self.draw_imgs:
                self.out_img_dir = self.out_dir / "result_images"
                self.out_img_dir.mkdir(exist_ok=True, parents=True)

        self.exclude_ccs = []
        if isinstance(exclude_ccs, str):
            self.exclude_ccs.append(exclude_ccs)
        if isinstance(exclude_ccs, list):
            self.exclude_ccs = [
                exclude_cc.lower().replace(" ", "") for exclude_cc in exclude_ccs
            ]

        self.preds = []
        self.annos = []
        self.exclude_ids = []

        self.read_input()

    def read_input(self):
        for anno_path in self.anno_dir.glob("*.json"):
            pred_path = self.pred_dir / anno_path.name
            sample_annos, sample_exclude_ids = self.read_anno_json(anno_path)
            self.annos.append(sample_annos)
            self.exclude_ids.append(sample_exclude_ids)
            if not pred_path.exists():
                print(f"could not find prediction for {anno_path.name}")
                self.preds.append([])
            else:
                self.preds.append(self.read_pred_json(pred_path))
            
            if self.draw_imgs:
                img_exists = False
                for img_type in Evaluater.IMG_TYPES:
                    img_path = self.img_dir / (anno_path.stem + img_type)
                    if img_path.exists():
                        img_exists = True
                        break
                        
                if img_exists:
                    self.img_paths.append(img_path)
                else:
                    print(f"Could not find image for {anno_path.name}")
                    self.img_paths.append(None)
        print()           
        print(f"Read {len(self.preds)} samples.")

    def read_pred_json(self, path:Path):
        with open(path, "r") as json_file:
            data = json.load(json_file)
        ccs = [dict2color_chart(cc) for cc in data]
        return ccs

    def read_anno_json(self, path:Path):
        
        with open(path, "r") as json_file:
            data = json.load(json_file)
        ccs = []
        exclude_ids = []
        for i, cc in enumerate(data):
            ccs.append(dict2color_chart(cc))
            if cc["name"].lower().replace(" ", "") in self.exclude_ccs:
                exclude_ids.append(i)
                #for result in data["shapes"]:
                #    bb = np.array(result["points"])
                #    bb = order_points(bb)
                #    bbs.append(bb)
        if len(exclude_ids) == 0:
            exclude_ids=None
        
        return ccs, exclude_ids
        

    def evaluate(self, eval_colors=False):
        """ Run evaluation.
        """
        
        # number of TPs, FPs, FNs per IOU threshold
        tps = [0] * len(self.thresholds)
        fps = [0] * len(self.thresholds)
        fns = [0] * len(self.thresholds)

        # evaluate every image
        for i, (sample_preds, sample_gt, sample_exclude_ids) in enumerate(zip(self.preds, self.annos, self.exclude_ids)):
            #print(img_preds)
            #print(self.img_paths[i].name)
            judge = Judge(sample_preds, sample_gt, sample_exclude_ids, on_corners=self.eval_corners)
            # evaluate every threshhold
            for id, thres in enumerate(self.thresholds):
                tps[id] += judge.measure_tps(thres, eval_colors)
                fps[id] += judge.measure_fps(thres, eval_colors)
                fns[id] += judge.measure_fns(thres, eval_colors)

                # draw images for thres
                if (thres == self.draw_threshold) and self.draw_imgs:
                    img_path = self.img_paths[i]

                    if img_path is None:
                        continue
                    
                    #sample_preds = np.array([cc.bounding_box for cc in sample_preds])
                    #sample_gt = np.array([cc.bounding_box for cc in sample_gt])
                    attr = "corners" if self.eval_corners else "bounding_box"
                    sample_preds = np.array([getattr(pred, attr) for pred in judge.preds])
                    sample_gt = np.array([getattr(gt, attr) for gt in judge.gts])
                    tp_ids = judge.get_tp_idx(thres)
                    fp_ids = judge.get_fp_idx(thres)
                    fn_ids = judge.get_fn_idx(thres)
                    img = cv.imread(img_path.as_posix())
                    drawn_img = self.draw_results(
                        img,
                        tp_bbs=sample_preds[tp_ids].astype(np.int32),
                        fp_bbs=sample_preds[fp_ids].astype(np.int32),
                        fn_bbs=sample_gt[fn_ids].astype(np.int32),
                    )
                    if self.write_results:
                        out_img_path = self.out_img_dir / img_path.name
                        cv.imwrite(out_img_path.as_posix(), drawn_img)
                    # else:
                    #   plt.imshow(drawn_img)
                    #    plt.show()

        results = []
        for id, thres in enumerate(self.thresholds):
            precision = measure_precision(tps[id], fps[id])
            recall = measure_recall(tps[id], fns[id])
            f1 = measure_f1(tps[id], fps[id], fns[id])
            
            # result dictionary
            result = {
                "threshold": thres,
                "tps": tps[id],
                "fps": fps[id],
                "fns": fns[id],
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

            results.append(result)

        results_df = pd.DataFrame(results)

        if self.write_results:
            out_path = self.out_dir / "results.csv"
            results_df.to_csv(out_path, sep=";")
        print()
        print("RESULTS")
        print(results_df)

    def draw_results(self, img, tp_bbs=[], fp_bbs=[], fn_bbs=[]):
        TP_COLOR = (0, 255, 0) # Green
        FP_COLOR = (255, 0, 0) # Red
        FN_COLOR = (0, 0, 255) # Blue

        if len(tp_bbs) > 0:
            tp_bbs = [tp_bb.reshape(-1, 1, 2) for tp_bb in tp_bbs]
            img = cv.polylines(img, tp_bbs, isClosed=True, color=TP_COLOR, thickness=3)

        if len(fp_bbs) > 0:
            fp_bbs = [fp_bb.reshape(-1, 1, 2) for fp_bb in fp_bbs]
            img = cv.polylines(img, fp_bbs, isClosed=True, color=FP_COLOR, thickness=3)

        if len(fn_bbs) > 0:
            fn_bbs = [fn_bb.reshape(-1, 1, 2) for fn_bb in fn_bbs]
            img = cv.polylines(img, fn_bbs, isClosed=True, color=FN_COLOR, thickness=3)

        return img

def main(pred_dir, anno_dir, img_dir, out_dir, exclude_ccs, eval_corners, eval_colors):
    evaluater = Evaluater(
        pred_dir=pred_dir, 
        anno_dir=anno_dir, 
        img_dir=img_dir, 
        out_dir=out_dir,
        exlude_ccs=exclude_ccs,
        eval_corners=eval_corners
    )
    evaluater.evaluate(eval_colors=eval_colors)

if __name__ == "__main__":
    args = parser.parse_args()

    main(
        args.prediction_directory,
        args.annotation_directory,
        args.image_directory,
        args.output_directory,
        args.exclude_ccs,
        args.eval_corners,
        args.eval_colors
    )
