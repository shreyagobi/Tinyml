# Lab 7: Visual Wake Words with Transfer Learning

**Aim:** Build a person / no-person image classifier with a pretrained MobileNetV2 at 96 × 96, quantize it to int8, and check it against the microcontroller memory limits.

**Files**
- `lab7/lab7_vww_transfer_learning.ipynb`: the notebook (outputs included).
- `lab7/lab7_vww_transfer_learning.py`: the code exported from the notebook.

**Method:** COCO images labelled person / no-person, balanced to 800 each. Split 1,120 train, 240 validation, 240 test. Stage 1 trains a new head on a frozen base; stage 2 fine-tunes the top 30 layers.

**Results (from the notebook output)**

| Metric | Float32 | INT8 |
|---|---|---|
| Size | 1,581.6 KB | 628.8 KB |
| Test accuracy | 80.00% | 73.75% |
| Recall | 74.17% | 61.67% |

Within budget: 629 KB flash (limit 1 MB) and about 139.5 KB peak RAM (limit 256 KB).

**Open:** the notebook recommends threshold 0.05 in one place and 0.09 in another. A final choice needs to be made and explained.

**Missing:** the five phone photos for the final task are not in the repository. The notebook downloads COCO when run.

Full write-up: [manual](https://github.com/shreyagobi/Tinyml/tree/main/manual).
