
import src.Utils.Utils as U
import src.Utils.ColorChart as CC
import src.Utils.Image as I

import math as math

class Clustering():

    def __init__(self, img:I.Image):
        """Clusters quadrilaterals and arranges them into grid structure.

        Args:
            img (I.Image): Image.
        """
        
        self._img = img 
        self._label_img = img.label

        self._grids : list[CC.Grid] = []
        self._registered_quads:list[bool] = []
        self._quads:list[CC.Quadrilateral] = []
        self._neighbourhood: list[dict] = []
        
        #! DEBUG
        #self.debug_img = np.zeros(img.shape, dtype=np.uint8)

    def cluster_quadrilaterals(self, quads:list[CC.Quadrilateral])->list[CC.Grid]:
        """Runs the clustering.

        Args:
            quads (list[CC.Quadrilateral]): Quadrilaterals to cluster.

        Returns:
            list[CC.Grid]: List of clusters. Quadrilaterals are arranged in a grid.
        """
        
        # init attributes
        self._quads = quads
        self._registered_quads = [False]*len(quads)
        for _ in range(len(quads)):
            self._neighbourhood.append({})
            
        # find all neighbour of all quadrilaterals 
        self._build_neighbourhood()

        # cluster quadrilaterals
        clusters = self._build_clusters()

        return clusters
        
    def _build_neighbourhood(self):
        """ Find every neighbour of every quadrilateral.
        """
        for quad in self._quads:
            self._find_neighbours(quad)

    def _find_neighbours(self, quad:CC.Quadrilateral):
        """ Find neighbour of one quadrilateral.

        Args:
            quad (CC.Quadrilateral): Quadrilateral.
        """

        projections = self._get_projections(quad)
        label = quad.label

        for ((i,j),p) in projections:
            if not ((0<=p[0]<self._label_img.shape[1]) and\
                (0<=p[1]<self._label_img.shape[0])):
                continue

            label_nb = self._label_img[p[1],p[0]]
            #check if  there is a quadrilateral at projected position
            if label_nb > 0: 
                # check if neighbour was already found
                if not (label_nb in self._neighbourhood[label-1]): 
                    neighbour = self._quads[label_nb-1]
                    # check if area is in interval
                    if 0.8<quad.area/neighbour.area<1.2:
                        # update neighbours of current quadrilateral
                        self._neighbourhood[label-1][label_nb]=(i, j)
                        # update neighbours of current neighbour
                        self._neighbourhood[label_nb-1][label] = (-1*i, -1*j)

    def _build_clusters(self)->list[CC.Grid]:
        """ Build clusters according to neighbourhoods.

        Returns:
            list[CC.Grid]: List of grids.
        """
        clusters = []
        current_label = 1

        queue = []

        while not all(self._registered_quads):
            # build new cluster 
            quad_id = self._registered_quads.index(False)
            quad = self._quads[quad_id]
            cluster = CC.Grid(label=current_label)
            
            # add to queue and mark as registered
            queue.append((quad, 0, 0))
            self._registered_quads[quad_id] = True

            # run clustering
            while len(queue) > 0:
                queue, cluster = self._cluster_quad_bfs(queue, cluster)

            if not (1 in cluster.shape):
                clusters.append(cluster)
                current_label += 1
        return clusters

    def _cluster_quad_bfs(self, queue:list, cluster:CC.Grid,)->tuple[list, list,CC.Grid]:
        # get quad
        quad, x, y = queue.pop()

        # add quad to grid
        cluster[x,y] = quad 

        # process neighbours of quad
        neighbours = self._neighbourhood[quad.label-1]

        for label_nb, (i,j) in neighbours.items():
            x_nb = x+i
            y_nb = y+j
            # neighbour is already registered
            if self._registered_quads[label_nb-1]:
                continue
            # visit neighbour if its not registered
            neighbour = self._quads[label_nb-1]
            #add neighbour to queue and mark as registered
            queue.append((neighbour, x_nb, y_nb))
            self._registered_quads[label_nb-1]=True

        return queue, cluster

    def _get_projections(self, quad:CC.Quadrilateral)->list:
        """ Projections from current quadrilateral.

        Args:
            quad (CC.Quadrilateral): Current quadrilateral.

        Returns:
            list: List of 8 projections in each of the 8 directions.
            Each projection is structured as [x,y, p] Where x and y are the relative
            positions in the grid and p is the projection vector in the image.
        """
        projections = [
            # horizontal and vertical directions
            [ 0,-1, quad.center + quad.c2tl + quad.c2tr], # top
            [ 1, 0, quad.center + quad.c2tr + quad.c2br], # right
            [ 0, 1, quad.center + quad.c2br + quad.c2bl], # bottom
            [-1, 0, quad.center + quad.c2bl + quad.c2tl], # left
            # diagonal directions
            [-1,-1, quad.center + 2*quad.c2tl], # top left
            [ 1,-1, quad.center + 2*quad.c2tr], # top right
            [ 1, 1, quad.center + 2*quad.c2br], # bottom rigt
            [-1, 1, quad.center + 2*quad.c2bl] # bottom left
        ]

        # round vector to discrete pixel coordinates
        projections_int = [
            ((i,j), (U.round_half_up(p)).astype(int)) for (i,j,p) in projections
        ]


        return projections_int
