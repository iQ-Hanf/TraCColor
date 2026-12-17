""" TraCColor: A Multi-Traget, Generic and Training-Free Color Chart Localizer. 

Run TraCColor on images containing color charts.

This module provides the command-line entry point for the TraCColor
localization pipeline.
"""

from pathlib import Path
from argparse import ArgumentParser, ArgumentTypeError
from math import inf

from src.TraCColor import TraCColor

from src.Utils.Utils import glob_imgs, read_img, write_img
from src.Utils.JSONHandler import save_results
import src.Utils.Image as I
from src.Utils.Logger import generalLoggerSettings, pipelineLoggerSettings, PipelineLogger

def parse_tuple(str:str, _type:type):
    # remove parenthesis
    for char in "()":
        str = str.replace(char, "")
    
    try:
        a_str, b_str = str.split(",")
        a = _type(a_str)
        b = _type(b_str)
    except:
        raise ArgumentTypeError(
            f"Invalid tuple format: '{str}'. Must be in the format (a,b) where a and b are numbers."
        )
    
    return (a,b)
    
def parse_tuple_int(str:str):
    return parse_tuple(str, int)

def parse_tuple_float(str:str):
    return parse_tuple(str, float)

def parse_arguments():
    parser = ArgumentParser(description="Run TraCColor automatic color chart detection.")
    parser.add_argument(
        "--image_directory",
        "-img_dir",
        type=Path,
        help="Directory containing images with color charts to detect.",
    )
    parser.add_argument(
        "--output_directory",
        "-out_dir",
        type=Path,
        help="Directory for writing results.",
    )

    ############## PARAMETER ##############
    parser.add_argument(
        "--bf_color",
        "-bf_c",
        type=float,
        default=150.0,
        help="Color parameter for bilateral filtering. Provide float."
    )

    parser.add_argument(
        "--bf_space",
        "-bf_s",
        type=float,
        default=150.0,
        help="Space parameter for bilateral filtering. Provide float.",
    )
    
    parser.add_argument(
        "--at_block_size",
        "-bs",
        type=int,
        default=25,
        help="Size of adaptive threshold mask. Provide integer.",
    )
    parser.add_argument(
        "--at_C",
        type=float,
        default=1.0,
        help="Constant of adaptive threshold. Provide float.",
    )

    parser.add_argument(
        "--area_interval",
        "-area",
        type=parse_tuple_int,
        default=(16,inf),
        help="Area interval of valid quadrilaterals as. Provide (min, max) as integer.",
    )

    parser.add_argument(
        "--convexity_interval",
        "-convexity",
        type=float,
        default=(0.9, 1.0),
        help="Convexity interval of valid quadrilaterals. Provide (min, max) as float.",
    )
    
    parser.add_argument(
        "--circularity_interval",
        "-circularity",
        type=parse_tuple_float,
        default=(0.55, 0.99),
        help="Circularity interval of valid quadrilaterals. Provide as float.",
    )

    parser.add_argument(
        "--colorful_threshold", "-colorful_thres", "-color_thres",
        type=float,
        default=10.0,
        help="Threshold for median of pairwise differneces between patch colors of a cluster to consider found clusters as as color chart."
    )

    parser.add_argument(
        "--match_colorcharts", "-match_ccs",
        nargs="*",
        type=Path,
        default=None,
        help="Path to directory or file with color chart templates to identify."
    )

    ############## LOGGING ############

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Suppress pipeline logs in console.",
    )
    parser.add_argument(
        "--save_intermediate",
        action="store_true",
        help="Save intermediate images.",
    )

    args = parser.parse_args()
    return args


@generalLoggerSettings
def main(
    img_dir: Path,
    out_dir: Path,

    bf_color:float=150.0,
    bf_space:float=150.0,
    at_block_size:int=11,
    at_C:float=1.0,
    area_interval:tuple[int,int]=(16, inf),
    convexity_interval:tuple[float,float]=(0.9,1.0),
    circularity_interval:tuple[float,float]=(0.55,0.99),
    colorful_thres:float=10.0,
    match_colorcharts:list[Path] = None,
    verbose: bool=False,
    save_intermediate=False,
):    
    # glob image paths
    img_paths = glob_imgs(img_dir)
    # create output directory
    out_dir.mkdir(exist_ok=True, parents=True)

    tccl = TraCColor(
        bf_color = bf_color,
        bf_space = bf_space,
        at_block_size = at_block_size,
        at_C = at_C,
        area_interval = area_interval,
        convexity_interval = convexity_interval,
        circularity_interval = circularity_interval,
        colorful_thres = colorful_thres,
        match_colorcharts = match_colorcharts
    )

    # iterate over image paths
    for img_path in img_paths:
        json_path = out_dir  / (img_path.stem + ".json")

        if json_path.exists():
            PipelineLogger.info(f"file already processed: {img_path.name}")
            continue

        PipelineLogger.info(f"processing {img_path.name}")
        
        # read image
        bgr_img = read_img(img_path)
        img = I.Image(bgr_img, name=img_path.stem)

        ccs, img= tccl.locate(img, verbose=verbose, save_intermediate=save_intermediate)

        results = []
        for cc in ccs:
            data = cc.to_dict()
            results.append(data)

        json_path = out_dir / (img_path.stem+".json")

        save_results(json_path, results)
    
        for intermediate_img, name in img.iter_intermediates():
            debug_path = out_dir / ((img_path.stem)+f"_{name}.png")
            write_img(debug_path.as_posix(),intermediate_img)

if __name__ == "__main__":
    args = parse_arguments()

    main(
        img_dir=args.image_directory,
        out_dir=args.output_directory,

        bf_color = args.bf_color,
        bf_space = args.bf_space,
        at_block_size = args.at_block_size,
        at_C = args.at_C,
        area_interval = args.area_interval,
        convexity_interval = args.convexity_interval,
        circularity_interval = args.circularity_interval,
        colorful_thres = args.colorful_threshold,
        match_colorcharts = args.match_colorcharts,

        verbose=args.verbose,
        save_intermediate=args.save_intermediate

    )
