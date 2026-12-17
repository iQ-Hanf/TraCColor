
from .Logic import Clustering
import src.Utils.ColorChart as CC
import src.Utils.Image as I

def cluster_quadrilaterals(quads:list[CC.Quadrilateral], img:I.Image)->list[CC.Grid]:
    """ Cluster all quadrilaterals and arranges them in grids.

    Args:
        quads (list[CC.Quadrilateral]): List of quadrilaterals to cluster.
        img (Image): Image.

    Returns:
        list[CC.Grid]: List of quadrilaterals clustered into grids.
    """
    clustering = Clustering(img=img)
    clusters = clustering.cluster_quadrilaterals(quads)

    return clusters



