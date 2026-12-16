# Comparative Performance of Foundation Model and Task-Specific CNN for Segmentation of Gland and Stromal Morphology on Digitized H&E-Stained Prostate Whole Slide Images

Code for gland-stroma segmentation in prostate histopathology, comparing U-Net, nnU-Net v2, and a UNI2-h encoder with a convolutional decoder.

## Setup
Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

UNI2-h weights are gated. Request access at https://huggingface.co/MahmoodLab/UNI2-h, then run `huggingface-cli login`.

## Files
| File | Purpose |
|---|---|
| `geojson_conv.py` | QuPath GeoJSON annotations to binary masks |
| `color_norm.ipynb` | Macenko stain normalization (reference: `target.png`) |
| `convert_40x_to_20x.py` | Downsample 40x patches to 20x |
| `splitting_2000_patches.py` | Split 2000x2000 test patches into quadrants |
| `make_nnunet_dataset.py` | Build the nnU-Net dataset |
| `unet.py` | Train and test U-Net |
| `nnunet.py` | Train and test nnU-Net |
| `uni.py` | Train and test UNI2-h |
| `stitch_quarters.py` | Stitch quadrant predictions |
| `smooth.py` | Smooth stitching seams |
| `lumen_postprocessing.py` | Lumen-aware postprocessing |
