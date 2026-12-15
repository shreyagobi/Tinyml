# Lab 4: Quantization-Aware Training (QAT) vs Post-Training Quantization

**Aim:** Compare a model trained with QAT against one converted with post-training quantization (PTQ) and a float32 baseline.

**Files**
- `lab4/lab4_qat.ipynb`: the notebook (outputs included).
- `lab4/lab4_qat.py`: the code exported from the notebook.

**Method:** Four motion classes (Still, Walk, Shake, Circular) from Phyphox accelerometer recordings. 1-second windows with 50% overlap. Trained a float32 CNN, converted it to int8 with PTQ, and fine-tuned a QAT version before converting.

**Results (from the notebook output)**

| Model | Size | Test accuracy |
|---|---|---|
| Float32 | 6.13 KB | 97.81% |
| PTQ int8 | 4.61 KB | 97.81% |
| QAT int8 | 4.94 KB | 98.91% |

**Missing:** the Phyphox zip recordings are not in the repository.

Full write-up: [manual](https://github.com/shreyagobi/Tinyml/tree/main/manual).
