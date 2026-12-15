# Lab 9: Person Detection with Visual Wake Words on ESP32

**Aim:** Run a person-detection model on a laptop camera pipeline, prepare it for an ESP32 with TensorFlow Lite Micro, and compare the two.

**Files**
- `lab9/lab9_vww_esp32.ipynb`: the ESP32 notebook (outputs included).
- `lab9/lab9_vww_esp32.py`: the code exported from the notebook.
- `lab9/vww_replication_160px.ipynb`: the 160 × 160 replication notebook (outputs included).
- `lab9/vww_replication_160px.py`: the code exported from the replication notebook.

**Results (laptop, 10 scenes, from the notebook output)**
- Accuracy 0.80 (8 of 10); precision, recall and F1 of 0.833 for the person class.
- Mean host inference 0.59 ms per frame; model size 293.52 KB.

**Replication notebook (from its output):** from-scratch 50.6% and ImageNet-pretrained 80.4% accuracy. Both int8 models are about 307–310 KB, above the 250 KB budget.

**Not yet done**
- ESP32 measurements (tensor arena, inference time, detection accuracy on the board) are blank.
- Failure case 1 still shows the placeholder "[enter recorded score]".

Full write-up: [manual](https://github.com/shreyagobi/Tinyml/tree/main/manual).
