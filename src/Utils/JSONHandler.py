import json
import numpy as np

from pathlib import Path
import src.Utils.ColorChart as CC

class Encoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.int64):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # if isinstance(obj, (Rejected, Maybe, Empty)):
        #     return {}
        if isinstance(
            obj,
            (
                CC.ColorChart,
                CC.Patch,
                #Color_Info,
            ),
        ):  
            return obj.__dict__

        return super().default(obj)

def save_results(json_path:Path, box_results:list): 
    """Saves box results to a given path. 

    Args:
        json_path (Path): Path to the saving destination. 
        box_results (list[Result]): Pipeline results as list of Result. 
    """
    with open(json_path, "w") as json_file:
        json.dump(box_results, json_file, cls=Encoder, indent=4)

