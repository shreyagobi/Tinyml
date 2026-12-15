# TinyML Lab Programs — Shreya G (2548553)

MSc Artificial Intelligence and Machine Learning · Tiny Machine Learning (MAI524B-5) · 2026

This repository holds the lab programs for the TinyML course. Each lab is on its own branch so it can be reviewed separately. The full lab manual (Word) is in [`manual/`](manual/ShreyaG_2548553_TinyML_Lab_Manual_Updated.docx) on this branch.

## Lab index

| Lab | Topic | Code | Status |
|---|---|---|---|
| 1 | Real-Time Rotational Dynamics & Edge-AI Payload Safety | [`lab-1`](https://github.com/shreyagobi/Tinyml/tree/lab-1) | Code from the manual; raw phyphox CSV not included |
| 2 | Multi-Class Human Activity Recognition & Quantization Analysis | [`lab-2`](https://github.com/shreyagobi/Tinyml/tree/lab-2) | Complete |
| 3 | Spell-Casting Wand: Gesture Classification (CIA-1) | [`lab-3`](https://github.com/shreyagobi/Tinyml/tree/lab-3) | Sensor input files not included |
| 4 | Quantization-Aware Training vs Post-Training Quantization | [`lab-4`](https://github.com/shreyagobi/Tinyml/tree/lab-4) | Complete; Phyphox recordings not included |
| 5 | Keyword Spotting: "yes" / "no" | [`lab-5`](https://github.com/shreyagobi/Tinyml/tree/lab-5) | Complete |
| 6 | Field Trial: Voice Emergency Stop | [`lab-6`](https://github.com/shreyagobi/Tinyml/tree/lab-6) | Streaming test needs re-running; several clips are generated, not recorded |
| 7 | Visual Wake Words with Transfer Learning | [`lab-7`](https://github.com/shreyagobi/Tinyml/tree/lab-7) | Complete; final threshold to be confirmed |
| 8 | Demonstration | — | Shown in class; not submitted |
| 9 | Person Detection with Visual Wake Words on ESP32 | [`lab-9`](https://github.com/shreyagobi/Tinyml/tree/lab-9) | Laptop results complete; ESP32 measurements pending |
| 10 | Full Lab Manual | [`manual/`](manual/ShreyaG_2548553_TinyML_Lab_Manual_Updated.docx) | Index of all labs with links |

## Repository layout

- `main`: this page, and the full lab manual in [`manual/`](manual/ShreyaG_2548553_TinyML_Lab_Manual_Updated.docx).
- `lab-N` branches: one per lab. Each branch opens on its own README with the aim, method, results, and anything still missing.

Lab 1's branch holds the code from the manual. Labs 2, 3, 4, 5, 7 and 9 hold the notebooks with their saved outputs, plus `.py` versions. Lab 6 holds the field-trial notebook, the Lab 5 model it uses, and the audio clips.

## For the evaluator

- Start with the lab index above. Each row links to the lab's branch.
- Each branch has the lab's results from its saved notebook output.
- Items marked **Missing** or **Open** are listed in the branch README and in the manual. They are not hidden.

## How to run

- The notebooks are written for **Google Colab**. Open a notebook from its branch (or download it) and run the cells top to bottom.
- Some cells upload files (`files.upload()`) or download datasets. The required files are listed in each lab's README where they are not included.
- Lab 3 expects the Phyphox CSVs and `Duel.zip`. Lab 4 expects the Phyphox zip recordings. Lab 9 needs a webcam and, for the hardware stage, an ESP32.

## Notes

- Code is exported to `.py` where the lab branch includes it. The notebook is always the reference version.
- Recordings made in Colab with generated data are labelled as generated in the notebook output. They are not real recordings.

## Author

Shreya G · Reg. no. 2548553
