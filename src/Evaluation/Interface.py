
from src.Evaluation.Logic import *
from src.Evaluation.Logic import Evaluater #Color_Evaluater, BBox_Evaluater, Corner_Evaluater
from pathlib import Path


def evaluate(
    pred_dir:Path, 
    anno_dir:Path,
    out_dir:Path = None,
    img_dir:Path = None,
    thresholds:list[float] = [0.5, 0.6, 0.7, 0.8, 0.9],
    draw_threshold:float = 0.5,
    eval_corners:bool=False,
    eval_colors:bool=False,
    #evaluation_method:str = "corners",
    exclude_ccs = None,
    ):

    evaluater = Evaluater(
        pred_dir=pred_dir, 
        anno_dir=anno_dir, 
        out_dir=out_dir,
        img_dir=img_dir, 
        thresholds=thresholds,
        draw_threshold=draw_threshold,
        eval_corners=eval_corners,
        exclude_ccs=exclude_ccs
    )

    evaluater.evaluate(eval_colors=eval_colors)

    
    