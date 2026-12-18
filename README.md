# TraCColor: A Multi-Target, Generic, and Training-Free Color Chart Localizer
This repository contains the official source code for TraCColor.

## Paper
If you use TraCColor in your work, please cite the paper:

> N. Arnhold, J. Eggert, H. Rennebaum, J. Macholdt, B. Möller.   
> TraCColor: A Multi-Target, Generic and Training-Free Color Chart Localizer,   
> Proc. of Intern. Conf. on Computer Vision Theory and Applications, Valletta / Malta, 2027.  


```bibtex
@inproceedings{arnhold2027traccolor,
    title={TraCColor: A Multi-Target, Generic and Training-Free Color Chart Localizer},
    author={Arnhold, Niclas and Eggert, Justus and Rennebaum, Heinrich and Macholdt, Janna and M{\"o}ller, Birgit},
    booktitle = {Proc. of Inter. Conf. on Computer Vision Theory and Applications (VISAPP)},
    year={2027},
    month={February},
    address={Valletta, Malta}
}
```

### Dependencies
- Python Version >= 3.11
- Numpy
- OpenCV
- scikit-image

The following additional dependencies are required to run `Evaluation.py`:
- Pandas
- Shapely 

## Installation
Install with [uv](https://docs.astral.sh/uv/):
```bash
uv sync --locked
```

or install with `requirements.txt`:
```bash
python -m pip install -r requirements.txt
```


### Run TraCColor
To run TraCColor with default parameters:
```bash
python Main.py -img_dir <path_to_image_directory> -out_dir <path_to_output_directory>
```
To display the available command-line options:
```bash
    python Main.py --help
``` 
### Command-line arguments
| Argument | Short form | Default | Description |
|---|---|---:|---|
| `--image_directory` | `-img_dir` | — | Directory containing images with color charts to detect. |
| `--output_directory` | `-out_dir` | — | Directory in which to write the results. |
| `--bf_color` | `-bf_c` | `150.0` | Color parameter for bilateral filtering. |
| `--bf_space` | `-bf_s` | `150.0` | Spatial parameter for bilateral filtering. |
| `--at_block_size` | `-bs` | `25` | Block size for adaptive thresholding. |
| `--at_C` | — | `1.0` | Constant used for adaptive thresholding. |
| `--area_interval` | `-area` | `(16, inf)` | Minimum and maximum area of valid quadrilaterals. |
| `--convexity_interval` | `-convexity` | `(0.9, 1.0)` | Valid convexity interval for quadrilaterals. |
| `--circularity_interval` | `-circularity` | `(0.55, 0.99)` | Valid circularity interval for quadrilaterals. |
| `--colorful_threshold` | `-colorful_thres`, `-color_thres` | `10.0` | Threshold for the median pairwise color differences between patches in a cluster. |
| `--match_colorcharts` | `-match_ccs` | `None` | Path to a file or directory containing color chart templates to identify. |
| `--verbose` | — | Off | Enable pipeline logging in the console. |
| `--save_intermediate` | — | Off | Save intermediate images. |

### Evaluate results
Run the evaluation by providing the prediction and annotation directories:
```bash
python Evaluation.py \
  -pred_dir <path_to_prediction_directory> \
  -anno_dir <path_to_annotation_directory>
```
To display the available command-line options:
```bash
    python Evaluation.py --help
``` 
### Command-line arguments
| Argument | Short form | Default | Description |
|---|---|---:|---|
| `--prediction_directory` | `-pred_dir` | — | Path to the directory containing prediction JSON files. |
| `--annotation_directory` | `-anno_dir` | — | Path to the directory containing annotation JSON files. |
| `--image_directory` | `-img_dir` | `None` | Optional path to the image directory. If provided, images are saved with true-positive (green), false-positive (red), and false-negative (blue) bounding boxes drawn on them. |
| `--output_directory` | `-out_dir` | `None` | Optional path to the output directory. If provided, evaluation results are saved to disk. |
| `--thresholds` | `-ious` | `0.5 0.6 0.7 0.8 0.9 0.95` | One or more thresholds used to classify detections as true positives, false positives, or false negatives. |
| `--draw_threshold` | — | `0.5` | Threshold used when drawing results on images. |
| `--eval_corners` | — | Off | Evaluate chart locations using the polygon defined by the chart corners. If omitted, use bounding boxes. |
| `--eval_colors` | — | Off | Evaluate patch colors. If omitted, evaluate color chart locations. |
| `--exclude_ccs` | — | `None` | Optional list of color chart model names to exclude from the evaluation. Model names must match the exact names specified in JSON-data. |

## Color chart templates
The template for the ColorChecker Classic, is provided in `./color_chart_teamplates/`.

To add custom templates, use the provided JSON file as an example. Each layout specifies the chart model name, the number of rows and columns, and the patch colors in RGB or Lab format. Patches are ordered from left to right and from top to bottom to form the template matrix.

## Output format
TraCColor outputs JSON files. Each JSON file contains a list of localized color charts. Each chart object includes:
- `id`: Identifier of the localized chart.
- `name`: Color chart model name.
- `homography`: Estimated projective transformation matrix.
- `alpha`: Patch-width parameter for the chart model.
- `chart`: Chart geometry.
- `patches`: List of detected patch locations and extracted color values.

Each `chart` object contains:
- `rows` and `columns`: number of patch rows and columns.
- `corners`: four chart corner points in image coordinates.
- `bounding_box`: four points describing an axis-aligned bounding box.

Each patch object contains:
- `id`: Patch identifier.
- `row` and `column`: Patch position in the chart, indexed from zero.
- `corners`: Four corner coordinates in the image.
- `center`: Patch center in the image.
- `rgb`: Extracted mean RGB values for the patch.

### Coordinate and indexing conventions
- Coordinate origin: Upper-left corner of the image.
- x-axis direction: Increases from left to right.
- y-axis direction: Increases from top to bottom.
- Coordinate units: Pixels.
- Coordinates refer to: The original, unscaled image.
- Chart corners: Defined as the outermost corners of the 4 outermost chart patches.
- Order of points: Top left, top right, bottom right, bottom left.

## Color space conventions
- RGB:
    - Color space: sRGB
    - Range: 0-255
- CIELAB:
    - Illuminant: D65
    - Standard observer: 2°

## TCCHemp
The TCCHemp dataset used with TraCColor is available in the [TCCHemp repository](https://doi.org/10.6084/m9.figshare.35394250).

## License
The TraCColor source code is released under the MIT License. See the [`LICENSE`](LICENSE) file for details.

The MIT License applies to the source code only. The dataset and any third-party materials may be subject to separate terms or licenses.

## Acknowledgements
This software resulted from work funded by the Federal Ministry of Research, Technology and Space (BMFTR); project DiP - iQ-Hanf, part of DiP Saxony-Anhalt Model region of the bioeconomy.
