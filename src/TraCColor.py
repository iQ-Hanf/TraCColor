""" TraCColor: A Multi-Traget, Generic and Training-Free Color Chart Localizer. 

TraCColor localization pipeline.
"""

import src.Utils.Image as I
import src.Utils.ColorChart as CC
import src.Utils.Utils as U

import src.Modules.ImagePreprocessing.Interface as IP
import src.Modules.QuadSegmentation.Interface as QS
import src.Modules.QuadClustering.Interface as QC
import src.Modules.GridValidation.Interface as GV
import src.Modules.ChartBuilding.Interface as CB
import src.Modules.ChartGrowing.Interface as CG
import src.Modules.ColorExtraction.Interface as CE
import src.Modules.ChartMatching.Interface as CM
from src.Utils.Logger import(pipelineLoggerSettings, PipelineLogger)

from math import inf
from pathlib import Path
import numpy as np
from itertools import cycle

import src.Utils.Utils as U 
#from pathlib import Path

class TraCColor():

    def __init__(
        self,
        bf_color:float=150.0,
        bf_space:float=150.0,
        at_block_size:int=11,
        at_C:float=1.0,
    
        area_interval:tuple[int,int]=(16, inf),
        convexity_interval:tuple[float,float]=(0.9,1.0),
        circularity_interval:tuple[float,float]=(0.55,0.99),
        colorful_thres:float=10.0,
        match_colorcharts:list[Path] = None
    ) :
        """TraCColor color chart localization pipeline.

        Args:
            bf_color (float, optional): Bilateral filter sigma color. Defaults to 150.0.
            bf_space (float, optional): Bilateral filter sigma space. Defaults to 150.0.
            at_block_size (int, optional): Adaptive threshold block size. Defaults to 11.
            at_C (float, optional): adaptive threhsold constant C. Defaults to 1.0.
            area_interval (tuple[int,int], optional): Min and max area of connected components. Defaults to (16, inf).
            convexity_interval (tuple[float,float], optional): Min and max convexity of connected components. Defaults to (0.9,1.0).
            circularity_interval (tuple[float,float], optional): Min and max circualirty of connected components. Defaults to (0.55,0.99).
            colorful_thres (float, optional): Minimum median color distance of patches. Defaults to 10.0.
            match_colorcharts (list[Path], optional): List of color chart templates to identify. Defaults to None.
        """

        # module ImagePreprocessing 
        self._bf_color = bf_color
        self._bf_space = bf_space
        self._at_block_size = at_block_size
        self._at_C = at_C

        # module QuadSegmentation
        self._area_interval = area_interval
        self._convexity_interval = convexity_interval
        self._circularity_interval = circularity_interval

        # module QuadValidation
        self._colorful_thres = colorful_thres

        # module ChartMatching 
        self._match_charts = match_colorcharts is not None

        if self._match_charts:
            if not isinstance(match_colorcharts, list):
                match_colorcharts = [match_colorcharts]
            self._ccms = self._read_colorchart_templates(match_colorcharts)
    
    def _read_colorchart_templates(self, match_colorcharts):
        ccm_paths = []
        for path in match_colorcharts:
            assert path.exists()
            if path.is_dir():
                ccm_paths += list(path.glob("*.json"))
            elif path.name[-4:] == "json":
                ccm_paths.append(path)
            else:
                PipelineLogger.warning(f"Could not find {path.as_posix()}")
        ccms = []
        for ccm_path in ccm_paths:
            ccm = CC.read_ccm(ccm_path)
            ccms.append(ccm)

        return ccms
    

    ### GETTER FUNCTIONS ###
    @property 
    def bf_color(self):
        return self._bf_color 
    
    @property 
    def bf_space(self):
        return self._bf_space
    
    @property
    def at_block_size(self):
        return self._at_block_size

    @property
    def at_C(self):
        return self._at_C

    @property 
    def area_interval(self):
        return self._area_interval

    @property
    def convexity_interval(self):
        return self._convexity_interval

    @property
    def circularity_interval(self):
        return self._circularity_interval
    
    @property
    def colorful_thres(self):
        return self._colorful_thres

    @pipelineLoggerSettings
    def locate(self, 
            img:I.Image,  
            verbose=False,
            save_intermediate:bool=False,
        )->tuple[list[CC.ColorChart], I.Image]:
    
        """ Run TraCColor pipeline on image.

        Args:
            img (Image): Image to process.
            verbose (bool): Verbose log output. Defaults to False.
            save_intermediate (bool): Save images of intermediate results.

        Returns:
            list[CC.ColorChart]: List of localized color charts and processed image. 
        """

        # 01 binarize image
        PipelineLogger.info("01 START PREPROCESSING IMAGE")
        img = IP.preprocess(
            img,
            bf_sigma_color = self.bf_color,
            bf_sigma_space = self.bf_space,
            at_block_size = self.at_block_size,
            at_constant = self.at_C
        )

        #* intermediate result
        if save_intermediate:
            img.add_intermediate(np.copy(img.bin), "bin")
        # 02 segment quadrilaterals
        PipelineLogger.info("02 START SEGMENTING quadrilateralS")
        quadrilaterals = QS.segment_quadrilaterals(
            img,
            area_interval=self.area_interval,
            convexity_interval=self.convexity_interval,
            circularity_interval=self.circularity_interval
        )
        PipelineLogger.info(f"found {len(quadrilaterals)} quadrilaterals")
        
        if len(quadrilaterals) < 4:
            PipelineLogger.warning("Could not find enough quadrilaterals in image.")
            return [], img#, []
        
        #* intermediate result
        if save_intermediate:
            img.add_intermediate(np.copy(img.bin), "quadrilaterals")

        # 03 cluster quadrilaterals into grids
        PipelineLogger.info(f"03 START CLUSTERING quadrilateralS")
        grids = QC.cluster_quadrilaterals(
            quadrilaterals,
            img
        )
        PipelineLogger.info(f"found {len(grids)} clusters")
        if len(grids) < 1:
            PipelineLogger.warning("Could not build any grid from found quadrilaterals.")
            return [], img#, []
        
        #* intermediate result
        if save_intermediate:
            img_clusters = np.zeros(img.shape, dtype=np.uint8)
            i = 1 
            for color in cycle([[255,0,255],[0,255,0], [0,0,255], [0,255,255]]):
                if i > len(grids):
                    break
                grid = grids[i-1]
                for quad in grid.to_list():
                    img_clusters = U.draw_polygon(
                        img_clusters, 
                        quad.corners,
                        color,
                        True
                    )
                i += 1
            img.add_intermediate(img_clusters, "clusters")
        

        # 04 validate grids 
        PipelineLogger.info(f"04 START VALIDATING GRIDS")
        grids = GV.validate_grids(
            grids,
            img, 
            self.colorful_thres
        )
        PipelineLogger.info(f"have {len(grids)} valid grids")
        if len(grids) < 1:
            PipelineLogger.warning("Could not find any valid grid.")
            return [], img
        
        #* intermediate result
        if save_intermediate:
            img_grids = np.zeros_like(img.bgr)
            for grid in grids:
                for quad in grid.to_list():
                    grid_coords = U.clip_coords(U.get_polygon_coords(quad.corners), img.shape)
                    img_grids[grid_coords[:,1], grid_coords[:,0]] = img.bgr[grid_coords[:,1], grid_coords[:,0]]
                    
            img.add_intermediate(img_grids, "valid_grids")
        
        # 05 build colorcharts out of grids
        PipelineLogger.info(f"05 START BUILDING COLORCHARTS")
        ccs = CB.build_colorcharts(
            grids,
            img
        )
        PipelineLogger.info(f"have {len(ccs)} color charts")
        if len(ccs) < 1:
            PipelineLogger.warning("Could not build any colorchart from valid grid(s).")
            return [], img#, []

        PipelineLogger.info(f"colorchart shapes:")
        for cc in ccs:
            PipelineLogger.info(f"colorchart {cc.label}: {cc.shape}")

        #* intermediate result
        if save_intermediate:
            img_cc = np.zeros_like(img.bgr)
            for cc in ccs:
                for patch in cc.to_list():
                    patch_coords = U.clip_coords(U.get_polygon_coords(patch.corners), img.shape)
                    img_cc[patch_coords[:,1], patch_coords[:,0]] = img.bgr[patch_coords[:,1], patch_coords[:,0]]
            img.add_intermediate(img_cc, "color_charts")

        # 06 grow colorcharts
        PipelineLogger.info(f"06 START GROWING COLORCHARTS")
        ccs = CG.grow_colorcharts(
            ccs,
            img
        )

        PipelineLogger.info(f"colorchart shapes:")
        for cc in ccs:
            PipelineLogger.info(f"colorchart {cc.label}: {cc.shape}")

        debug_cg = np.zeros(img.shape, dtype=np.uint8)
        bgr_img = img.bgr
        for cc in ccs:
            for patch in cc.to_list():
                patch_coords = U.clip_coords(U.get_polygon_coords(patch.corners), img.shape)
                debug_cg[patch_coords[:,1], patch_coords[:,0]] = bgr_img[patch_coords[:,1], patch_coords[:,0]]
        
        # 07 color extraction
        ccs = CE.extract_colors(ccs, img)

        if self._match_charts:
            # 08 CCM matching
            ccs = CM.match_colorcharts(ccs, self._ccms, img)
            ccs = CE.extract_colors(ccs, img)

        detection_img = np.copy(img.bgr)
        for cc in ccs:
            detection_img = cc.draw_to_img(detection_img)
        img.add_intermediate(detection_img, "detection")

        PipelineLogger.info(f"FINISHED PIPELINE")
        return ccs, img
