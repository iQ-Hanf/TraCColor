import numpy as np
from shapely import Polygon
from src.Utils.Utils import cosine_sim
from src.Utils.ColorChart import ColorChart

def measure_iou(poly_a:Polygon, poly_b:Polygon):
    if not(poly_a.is_valid and poly_b.is_valid):
        return 0.0

    inter = poly_a.intersection(poly_b).area
    if inter == 0.0:
        return 0.0

    union = poly_a.area + poly_b.area - inter

    return inter / union

def measure_cosine_sim(colors_a, colors_b):
    if len(colors_a) != len(colors_b):
        return 0.0 

    sims = []
    #* if there is no color for a given patch, ignore it
    for color_a, color_b in zip(colors_a, colors_b):
        if (color_a is None) or (color_b is None):
            continue
        else:
            sims.append(cosine_sim(color_a, color_b))

    return np.mean(sims)

def measure_precision(tps, fps):
    if (tps + fps) == 0:
        return 1.0
    return tps / (tps + fps)


def measure_recall(tps, fns):
    if (tps + fns) == 0:
        return 1.0
    return tps / (tps + fns)


def measure_f1(tps, fps, fns):
    return tps / (tps + 0.5 * (fps + fns))

class Judge():
    def __init__(
        self, 
        preds:list[ColorChart], 
        gts:list[ColorChart], 
        exclude_ids=None, 
        on_corners=False
    ):
        
        self.preds = preds 
        self.gts = gts 

        self.pred_boxes = []
        self.gt_boxes = []
        
        if on_corners:     
            # corners of every colorchecker as polygon
            self.pred_boxes = [Polygon(pred.corners) for pred in self.preds]
            self.gt_boxes = [Polygon(gt.corners) for gt in gts]
        else:
            # bounding box of every colorchecker as polygon
            self.pred_boxes = [Polygon(pred.bounding_box) for pred in self.preds]
            self.gt_boxes = [Polygon(gt.bounding_box) for gt in gts]

        # patch colors of every colorchecker as array
        self.pred_colors = []
        self.gt_colors = []

        for cc in self.preds:
            cc_colors = [patch.rgb for patch in cc.to_list(return_empty=True)]
            self.pred_colors.append(cc_colors)
        
        for cc in self.gts:
            cc_colors = [patch.rgb for patch in cc.to_list(return_empty=True)]
            self.gt_colors.append(cc_colors)

        self.has_pred = len(self.preds) > 0
        self.has_gt = len(self.gts) > 0

        if self.has_pred:
            self.pred_matches = np.rec.array(
                [(-1, 0.0, -1.0)] * self.n_preds,
                dtype=[("gt_id", np.int32), ("sim_box", np.float32), ("sim_color", np.float32)],
            )

        if self.has_gt:
            self.gt_matches = np.rec.array(
                [(-1, 0.0, -1.0)] * self.n_gts,
                dtype=[("pred_id", np.int32), ("sim_box", np.float32), ("sim_color", np.float32)],
            )

        if self.has_pred and self.has_gt:
            self._match()
        
        # remove some gt, prediction pairs from analysis
        # used for evaluating specific colorcheckers
        if exclude_ids is not None and self.has_gt:
            self._ignore_ids(exclude_ids)
    
    def _ignore_ids(self, exclude_ids):
        if self.has_pred:
            # remove predictions that are matched to an excluded gt
            exclude_pred_ids = self.gt_matches[exclude_ids].pred_id
            exclude_pred_ids = exclude_pred_ids[exclude_pred_ids > -1]
            include_pred_idx = np.ones(self.n_preds, dtype=bool)
            include_pred_idx[exclude_pred_ids] = False
            self.pred_matches = self.pred_matches[include_pred_idx]
            
            include_pred_ids = np.flatnonzero(include_pred_idx)
            self.preds = [self.preds[i] for i in include_pred_ids]
            self.pred_boxes = [self.pred_boxes[i] for i in include_pred_ids] 
            self.pred_colors = [self.pred_colors[i] for i in include_pred_ids]

        # remove gts
        include_gt_idx = np.ones(self.n_gts, dtype=bool)
        include_gt_idx[exclude_ids] = False 
        self.gt_matches = self.gt_matches[include_gt_idx]

        include_gt_ids = np.flatnonzero(include_gt_idx)
        self.gts = [self.gts[i] for i in include_gt_ids]
        self.gt_boxes = [self.gt_boxes[i] for i in include_gt_ids] 
        self.gt_colors = [self.gt_colors[i] for i in include_gt_ids]

    def _match(self):
        #n_matches = min(len(self.gts), len(self.preds)) # max number of possible matches
        
        # matrix contains similarity of every prediction with every ground truth 
        sim_matrix = np.full((self.n_preds, self.n_gts), fill_value=0.0, dtype=float)
        for pred_id, pred_box in enumerate(self.pred_boxes):
            for gt_id, gt_box in enumerate(self.gt_boxes):
                sim = self._measure_box_sim(pred_box, gt_box)
                sim_matrix[pred_id, gt_id] = sim

        # max number of matches is min number of preds or gts
        n_matches = min(self.n_preds, self.n_gts)
        
        # find max similarities
        for i in range(n_matches):
            # pair with max sim
            match_pair = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)

            sim_box = sim_matrix[match_pair]
            pred_id, gt_id = match_pair   

            sim_color = self._measure_color_sim(self.pred_colors[pred_id], self.gt_colors[gt_id])

            # set match
            self.pred_matches[pred_id] = (gt_id, sim_box, sim_color) 
            self.gt_matches[gt_id] = (pred_id, sim_box, sim_color) 

            # set all other matches for this pair to min
            sim_matrix[pred_id, :] = -np.inf
            sim_matrix[:, gt_id] = -np.inf

    @staticmethod
    def _measure_box_sim(pred, gt):
        return measure_iou(pred, gt) 

    @staticmethod
    def _measure_color_sim(pred, gt):
        return measure_cosine_sim(pred,gt)

    @property
    def n_preds(self):
        return len(self.preds)

    @property
    def n_gts(self):
        return len(self.gts)

    def get_tp_idx(self, thres_sim: float = 0.5, on_color=False):
        # get index of every prediction with iou>=thres
        if self.has_pred and self.has_gt:
            pred_sim = self.pred_matches.sim_color if on_color else \
            self.pred_matches.sim_box
            return pred_sim >= thres_sim
        return np.array([], dtype=bool)

    def get_fp_idx(self, thres_sim: float = 0.5, on_color=False):
        # get index of every prediction with iou<thres
        if self.has_pred:
            pred_sim = self.pred_matches.sim_color if on_color else \
            self.pred_matches.sim_box
            return pred_sim < thres_sim
        return np.array([], dtype=bool)

    def get_fn_idx(self, thres_sim: float = 0.5, on_color=False):
        # get index of every ground truth with iou<thres
        if self.has_gt:
            gt_sim = self.gt_matches.sim_color if on_color else \
            self.gt_matches.sim_box
            return gt_sim < thres_sim
        return np.array([], dtype=bool)

    def measure_tps(self, thres_sim: float = 0.5, on_color=False) -> int:
        return np.sum(self.get_tp_idx(thres_sim, on_color))

    def measure_fps(self, thres_sim: float = 0.5, on_color=False) -> int:
        return np.sum(self.get_fp_idx(thres_sim, on_color))

    def measure_fns(self, thres_sim: float = 0.5, on_color=False) -> int:
        return np.sum(self.get_fn_idx(thres_sim, on_color))

    def measure_precision(self, thres_sim: float = 0.5, on_color=False):
        tps = self.measure_tps(thres_sim, on_color)

        return tps / self.n_preds

    def measure_recall(self, thres_sim: float = 0.5, on_color=False):
        tps = self.measure_tps(thres_sim, on_color)

        return tps / (self.n_gts)

    def measure_f1(self, thres_sim: float = 0.5, on_color=False):
        prec = self.measure_precision(thres_sim, on_color)
        rec = self.measure_recall(thres_sim, on_color)

        return (2 * prec * rec) / (prec + rec)
