# Lab 3: Spell-Casting Wand: Gesture Classification from Phone Sensors (CIA-1)

**Aim:** Classify four spell gestures (idle, protego, expelliarmus, leviosa) from phone accelerometer and gyroscope data, using a model under 2,000 parameters, then quantize it.

**Files**
- `lab3/lab3_spell_wand_cia1.ipynb`: the notebook (outputs included).
- `lab3/lab3_spell_wand_cia1.py`: the code exported from the notebook.

**Method:** 1.5 s windows, 0.5 s step, 23 features per window. Time-based split (75% train, 25% test). Standardized with saved training statistics (`scaler.json`). Dense networks of 556 and 340 parameters, then Float32, Float16, dynamic-range and full-int8 TFLite.

**Results (from the notebook output)**
- Own recordings: 100% test accuracy for all four spells; INT8 model about 3.7 KB.
- Second phone's duel recording: about 55% accuracy. The model does not generalize to a different phone.

**Missing:** the spell CSVs, `Accelerometer.csv`, `Gyroscope.csv` and `Duel.zip` are not in the repository. The notebook expects them when run.

Full write-up: [manual](https://github.com/shreyagobi/Tinyml/tree/main/manual).
