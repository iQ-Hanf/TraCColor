from .Logic import *
import src.Utils.Image as I
import src.Utils.ColorChart as CC

def validate_grids(grids:list[CC.Grid], img:I.Image, thres:float=10.0)->list[CC.Grid]:
    """Check if the found grids have sufficient chromaticity variation.

    Args:
        grids (list[CC.Grid]): List of found grids.
        img (I.Image): Image.
        threshold (float, optional): Threshold for min pairwise distance. Defaults to 10.0.

    Returns:
        list[CC.Grids]: Valid grids.
    """
    valid_grids = []
    for grid in grids:
        is_valid = validate_grid(grid, img, thres=thres)
        if is_valid:
            valid_grids.append(grid)
    
    return valid_grids

