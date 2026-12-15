# Lab 5: Keyword Spotting: "yes" / "no" Recognition with a Tiny CNN

**Aim:** Train a small CNN to recognize "yes" and "no" from short audio clips, and compare float and int8 TFLite versions.

**Files**
- `lab5/lab5_keyword_spotting.ipynb`: the notebook (outputs included).
- `lab5/lab5_keyword_spotting.py`: the code exported from the notebook.

**Method:** Four classes: yes, no, unknown words and silence. MFCC features. Small CNN with 8,935 parameters.

**Results (from the notebook output)**

| Model | Size | Test accuracy |
|---|---|---|
| TFLite float32 | 38.7 KB | 87.53% |
| TFLite int8 | 13.8 KB | 87.79% |

**To run:** open in Google Colab. The dataset downloads automatically.

**Note:** the Lab 6 notebook quotes 98.4% for this model. That figure is not in the Lab 5 output, so it is not used here.

Full write-up: [manual](https://github.com/shreyagobi/Tinyml/tree/main/manual).
