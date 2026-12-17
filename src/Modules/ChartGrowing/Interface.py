from .Logic import Grower

import src.Utils.ColorChart as CC
import src.Utils.Image as I

def grow_colorcharts(ccs:list[CC.ColorChart], img:I.Image)->list[CC.ColorChart]:
    """ Color chart expansion using homography.

    Args:
        ccs (list[CC.ColorChart]): List of color charts.
        img (I.Image): Image.

    Returns:
        list[CC.ColorChart]: _description_
    """
    for cc in ccs:
        grower = Grower(cc, img)
        grower.grow()

    return ccs