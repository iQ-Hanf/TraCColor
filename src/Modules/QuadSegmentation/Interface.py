
from .Logic import QuadSegmentor
from src.Utils.Image import Image
import src.Utils.ColorChart as CC

def segment_quadrilaterals(
        img: Image,
        area_interval: tuple[int, int],
        circularity_interval: tuple[float, float],
        convexity_interval: tuple[float, float],
) -> list[CC.Quadrilateral]:
    """Detect patch candidates as quadrialterals.

    Args:
        img (Image): Image.
        area_interval (tuple[int, int]): Valid area interval of patch candidates (min, max).
        circularity_interval (tuple[float, float]): Valid circularity interval of patch candidates (min, max).
        convexity_interval (tuple[float, float]): Valid convexity interval of patch candidates (min, max).

    Returns:
        list[CC.Quadrilateral]: List of detected patch candidates.
    """
    
    quad_segmentor= QuadSegmentor(
        img=img,
        area_interval=area_interval,
        circularity_interval=circularity_interval,
        convexity_interval=convexity_interval
    )

    quads = quad_segmentor.segment_quads()
    
    return quads

    
    
    
