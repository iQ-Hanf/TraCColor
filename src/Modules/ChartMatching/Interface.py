
from .Logic import ChartMatcher
import src.Utils.ColorChart as CC
import src.Utils.Image as I

def match_colorcharts(ccs:list[CC.ColorChart], ccms:list[CC.ColorChart], img:I.Image)->list[CC.ColorChart]:
    """ Indentifies color chart type via template matching.

    Args:
        ccs (list[CC.ColorChart]): Localized color charts.
        ccms (list[CC.ColorChart]): Color chart templates.
        img (I.Image): Image.

    Returns:
        list[CC.ColorChart]: Identified color charts.
    """
    matcher = ChartMatcher(ccms=ccms, img=img)

    matched = []
    for cc in ccs:
        cc_matched = matcher.match(cc)
        matched.append(cc_matched)
    
    return matched
