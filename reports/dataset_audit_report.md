# AGROSARTHI Dataset Audit Report
- **Dataset Root:** `datasets\agrosarthi_raw`
- **data.yaml:** `datasets\agrosarthi_raw\data.yaml`
- **Detected Format:** `yolo_bbox`
- **Number of Classes:** 10
- **Splits Found:** train, valid, test

## Class Mapping
- `0`: Tomato Bacterial Spot
- `1`: Tomato Early blight
- `2`: Tomato Late blight
- `3`: Tomato Leaf Mold
- `4`: Tomato Septoria leaf spot
- `5`: Tomato Spider mites Two-spotted spider mite
- `6`: Tomato Target Spot
- `7`: Tomato Yellow Leaf Curl Virus
- `8`: Tomato healthy
- `9`: Tomato mosaic virus

## Split Image Counts
- **train:** 23154 images
- **valid:** 1923 images
- **test:** 1046 images

## Overall Class Instance Distribution
- **Tomato Early blight:** 3527 (13.46%)
- **Tomato Spider mites Two-spotted spider mite:** 3294 (12.57%)
- **Tomato Leaf Mold:** 3237 (12.35%)
- **Tomato Septoria leaf spot:** 3222 (12.29%)
- **Tomato Yellow Leaf Curl Virus:** 3220 (12.29%)
- **Tomato Target Spot:** 3066 (11.70%)
- **Tomato mosaic virus:** 2917 (11.13%)
- **Tomato healthy:** 2130 (8.13%)
- **Tomato Bacterial Spot:** 1278 (4.88%)
- **Tomato Late blight:** 315 (1.20%)

## Integrity Checks
- Missing annotations: 0
- Orphan annotations: 0
- Empty label files (background/unannotated): 0
- Corrupted images: 0
- Exact duplicate image groups: 0
- Cross-split duplicate groups (potential leakage): 0
- Malformed annotation lines: 0