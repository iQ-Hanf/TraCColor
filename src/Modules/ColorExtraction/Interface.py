from . Logic import ColorExtractor

import src.Utils.Image as I
import src.Utils.ColorChart as CC 

def extract_colors(ccs:list[CC.ColorChart], img:I.Image)->list[CC.ColorChart]:
    """Extracts patch colors from image at localized postions.

    Args:
        ccs (list[CC.ColorChart]): Localized color charts.
        img (I.Image): Image.

    Returns:
        list[CC.ColorChart]: Color charts with patch colors.
    """

    color_extractor = ColorExtractor(img)

    for cc in ccs:
        color_extractor.extract_colors(cc)

    return ccs