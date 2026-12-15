# Lab 2: Multi-Class Human Activity Recognition & Quantization Analysis

**Aim:** Recognize idle, walking and situps from phone accelerometer data, then compare the model before and after quantization.

**Files**
- `lab2/lab2_har_quantization.ipynb`: the notebook (outputs included).
- `lab2/lab2_har_quantization.py`: the code exported from the notebook.

**Method:** 1-second windows at 100 Hz, three features per window (mean, standard deviation, RMS). Small dense network (128-64-32-3). Compared Float32, dynamic range, Float16 and full int8 TFLite models.

**Results (from the notebook output)**

| Model | Size | Accuracy |
|---|---|---|
| Float32 | 45.18 KB | 97.62% |
| Dynamic range | 16.37 KB | 97.62% |
| Float16 | 24.77 KB | 97.62% |
| Full integer (int8) | 19.45 KB | 97.62% |

**To run:** open in Google Colab. The notebook asks you to upload `idle.csv`, `walking.csv` and `situps.csv`.

**Missing:** the phyphox recordings are not in the repository. The outputs above are from the saved notebook.

Full write-up: [manual](https://github.com/shreyagobi/Tinyml/tree/main/manual).
