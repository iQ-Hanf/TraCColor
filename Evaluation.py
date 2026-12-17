""" Evaluation of color chart localization.
"""

from src.Evaluation import Interface as E

from pathlib import Path
from argparse import ArgumentParser

parser = ArgumentParser(description="Evaluation of color chart localization.")
parser.add_argument(
    "--prediction_directory",  "-pred_dir", 
    type=Path,
    help="Path to prediction directory containing JSONs."
    )
parser.add_argument(
    "--annotation_directory", "-anno_dir", 
    type=Path,
    help="Path to annotation directory containing JSONs."
    )
parser.add_argument(
    "--image_directory", "-img_dir", 
    type=Path, 
    default=None,
    help="Path to image directory. If given, draws TPs (green), FPs (red), \
        FNs (blue) bounding boxes into images."
)
parser.add_argument(
    "--output_directory", "-out_dir", 
    type=Path, 
    default=None,
    help="Path to output directory. If given saves results on disk."
)

parser.add_argument(
    "--thresholds", "-ious", 
    nargs="+",
    type=float, 
    default=[0.5,0.6,0.7,0.8,0.9,0.95],
    help="List of thresholds for considering TPs, FPs, FNs. E.g. '0.5 0.75 0.9 0.95'"
)

parser.add_argument(
    "--draw_threshold",
    type=float,
    default=0.5,
    help="Threshold for drawing."
)

parser.add_argument("--eval_corners", action="store_true", help="If actviated colorchart location is polygon of corners else bounding box.")
parser.add_argument("--eval_colors", action="store_true", help="If actviated evaluation is based on patch colors else on color chart location.")

parser.add_argument(
    "--exclude_ccs", 
    type=str, 
    nargs="*", 
    required=False, 
    default=None,
    help = "Names of ColorCharts which are to be excluded from analysis."
    )

def main(pred_dir, anno_dir, out_dir, img_dir, thresholds, draw_threshold, eval_corners, eval_colors, exclude_ccs):
    E.evaluate(
        pred_dir=pred_dir, 
        anno_dir=anno_dir, 
        out_dir = out_dir,
        img_dir=img_dir, 
        thresholds=thresholds,
        draw_threshold=draw_threshold,
        eval_corners = eval_corners,
        eval_colors=eval_colors,
        exclude_ccs = exclude_ccs
    )


if __name__ == "__main__":
    args = parser.parse_args()

    main(
        pred_dir=args.prediction_directory,
        anno_dir=args.annotation_directory,
        out_dir=args.output_directory,
        img_dir=args.image_directory,
        thresholds=args.thresholds,
        draw_threshold=args.draw_threshold,
        eval_corners=args.eval_corners,
        eval_colors=args.eval_colors,
        exclude_ccs = args.exclude_ccs
    )
