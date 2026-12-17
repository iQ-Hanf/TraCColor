from .Logic import ChartBuilder
import src.Utils.ColorChart as CC
import src.Utils.Image as I

def build_colorcharts(grids:list[CC.Grid], img:I.Image)->list[CC.ColorChart]:
    """ Build colorcharts out of valid grids. 

    Args:
        grids (list[Grid]): Valid grids of clustered quadrilaterals.
        img (Image): Image.

    Returns:
        list[CC.ColorChart]: List of color charts.
    """
    cc_builder = ChartBuilder(img) 

    ccs = []

    for grid in grids:
        cc = cc_builder.build_chart(grid)
        if cc is not None:
            ccs.append(cc)
    
    return ccs