# !pip install -q tensorflow-model-optimization tf_keras
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"   # set before importing tensorflow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
import tensorflow_model_optimization as tfmot

import glob, zipfile, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

tf.keras.utils.set_random_seed(42)        # repeatable results
print("TensorFlow:", tf.__version__)

CLASSES = ["Still", "Walk", "Shake", "Circular"]

def find_zip(c):
    m = [z for z in glob.glob("*.zip") if c.lower() in z.lower()]
    return m[0] if m else None

# In Colab: if the four Phyphox zip files are not in the working folder, ask for them
if not all(find_zip(c) for c in CLASSES):
    from google.colab import files
    files.upload()

raw = {}
for c in CLASSES:
    with zipfile.ZipFile(find_zip(c)) as z:
        z.extractall(c)
    df = pd.read_csv(os.path.join(c, "Raw Data.csv"))
    df.columns = ["t", "ax", "ay", "az", "abs"]
    raw[c] = df
    fs_est = 1 / df["t"].diff().median()
    print(f"{c:9s}: {len(df):6d} samples, {df['t'].iloc[-1]:6.1f} s, about {fs_est:.0f} Hz")

fig, ax = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
for i, c in enumerate(CLASSES):
    d = raw[c][(raw[c]["t"] > 20) & (raw[c]["t"] < 25)]
    for col in ["ax", "ay", "az"]:
        ax[i].plot(d["t"], d[col], lw=0.8, label=col)
    ax[i].set_title(c); ax[i].set_ylabel("m/s²"); ax[i].grid(alpha=0.3)
ax[0].legend(ncol=3, loc="upper right"); ax[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()

FS      = 100     # Hz
WIN     = 100     # window length: 100 samples = 1 s
STEP    = 50      # 50 % overlap
TRIM    = 2 * FS  # drop the first and last 2 s (starting/stopping the recording)
TRAIN_FRAC = 0.8

def make_windows(sig, label):
    X = [sig[s:s + WIN] for s in range(0, len(sig) - WIN + 1, STEP)]
    return np.array(X, dtype=np.float32), np.full(len(X), label)

Xtr, ytr, Xte, yte = [], [], [], []
for label, c in enumerate(CLASSES):
    sig = raw[c][["ax", "ay", "az"]].values[TRIM:-TRIM]
    cut = int(TRAIN_FRAC * len(sig))            # split in time BEFORE windowing
    a, b = make_windows(sig[:cut], label); Xtr.append(a); ytr.append(b)
    a, b = make_windows(sig[cut:], label); Xte.append(a); yte.append(b)

X_train, y_train = np.concatenate(Xtr), np.concatenate(ytr)
X_test,  y_test  = np.concatenate(Xte), np.concatenate(yte)

# normalise each axis using training statistics only
mean = X_train.mean(axis=(0, 1)); std = X_train.std(axis=(0, 1))
X_train = (X_train - mean) / std
X_test  = (X_test  - mean) / std

# shape (windows, 100, 1, 3): time x 1 x axes, so Conv2D layers can be used
X_train = X_train[:, :, None, :]; X_test = X_test[:, :, None, :]

p = np.random.default_rng(42).permutation(len(X_train))
X_train, y_train = X_train[p], y_train[p]

print("Train:", X_train.shape, " Test:", X_test.shape)
print("Train windows per class:", np.bincount(y_train), "| Test windows per class:", np.bincount(y_test))

def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WIN, 1, 3)),
        tf.keras.layers.Conv2D(8, (5, 1), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 1)),
        tf.keras.layers.Conv2D(16, (5, 1), activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])

model = build_model()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

hist = model.fit(X_train, y_train, epochs=30, batch_size=32,
                 validation_split=0.15, verbose=0)
print(f"Final train acc: {hist.history['accuracy'][-1]:.3f} | val acc: {hist.history['val_accuracy'][-1]:.3f}")

_, base_keras_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Baseline (Keras, float32) test accuracy: {base_keras_acc * 100:.2f} %")

def evaluate_tflite(path, X, y):
    """Run a .tflite model one window at a time. Returns accuracy (%) and average latency (ms)."""
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]

    def prep(x):
        if inp["dtype"] == np.int8:                       # float -> int8 using the model's own scale
            scale, zero = inp["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        return x

    it.set_tensor(inp["index"], prep(X[:1])); it.invoke()  # warm-up
    correct, total = 0, 0.0
    for i in range(len(X)):
        it.set_tensor(inp["index"], prep(X[i:i + 1]))
        t0 = time.perf_counter(); it.invoke(); total += time.perf_counter() - t0
        correct += int(np.argmax(it.get_tensor(out["index"])[0]) == y[i])
    return 100 * correct / len(X), 1000 * total / len(X)

def size_kb(path):
    return os.path.getsize(path) / 1024

# Float32 baseline as a TFLite file, so all three models are measured the same way
conv = tf.lite.TFLiteConverter.from_keras_model(model)
open("baseline_float32.tflite", "wb").write(conv.convert())

base_acc, base_lat = evaluate_tflite("baseline_float32.tflite", X_test, y_test)
print(f"Float32 baseline: {size_kb('baseline_float32.tflite'):.2f} KB | {base_acc:.2f} % | {base_lat:.4f} ms")

def representative_dataset():
    for i in range(min(200, len(X_train))):
        yield [X_train[i:i + 1]]

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative_dataset
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
open("ptq_int8.tflite", "wb").write(conv.convert())

ptq_acc, ptq_lat = evaluate_tflite("ptq_int8.tflite", X_test, y_test)
print(f"PTQ full INT8: {size_kb('ptq_int8.tflite'):.2f} KB | {ptq_acc:.2f} % | {ptq_lat:.4f} ms")

qat_model = tfmot.quantization.keras.quantize_model(model)   # starts from the trained baseline weights
qat_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
qat_model.summary()

hist_q = qat_model.fit(X_train, y_train, epochs=10, batch_size=32,
                       validation_split=0.15, verbose=0)
print(f"QAT fine-tune, final train acc: {hist_q.history['accuracy'][-1]:.3f} | val acc: {hist_q.history['val_accuracy'][-1]:.3f}")

_, qat_keras_acc = qat_model.evaluate(X_test, y_test, verbose=0)
print(f"QAT model (Keras, fake-quant) test accuracy: {qat_keras_acc * 100:.2f} %")

conv = tf.lite.TFLiteConverter.from_keras_model(qat_model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
# no representative dataset: the ranges were learned during QAT
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
open("qat_int8.tflite", "wb").write(conv.convert())

qat_acc, qat_lat = evaluate_tflite("qat_int8.tflite", X_test, y_test)
print(f"QAT full INT8: {size_kb('qat_int8.tflite'):.2f} KB | {qat_acc:.2f} % | {qat_lat:.4f} ms")

for f in ["ptq_int8.tflite", "qat_int8.tflite"]:
    it = tf.lite.Interpreter(model_path=f); it.allocate_tensors()
    print(f, "| input:", it.get_input_details()[0]["dtype"].__name__, "| output:", it.get_output_details()[0]["dtype"].__name__)

results = pd.DataFrame({
    "Model": ["Float32 baseline", "PTQ full INT8", "QAT full INT8"],
    "Size (KB)": [size_kb("baseline_float32.tflite"), size_kb("ptq_int8.tflite"), size_kb("qat_int8.tflite")],
    "Test accuracy (%)": [base_acc, ptq_acc, qat_acc],
    "Avg latency (ms)": [base_lat, ptq_lat, qat_lat],
}).round({"Size (KB)": 2, "Test accuracy (%)": 2, "Avg latency (ms)": 4})
print(f"Test windows: {len(X_test)}")
results

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, col in zip(ax, ["Size (KB)", "Test accuracy (%)", "Avg latency (ms)"]):
    bars = a.bar(results["Model"], results[col], color=["C0", "C1", "C2"])
    a.bar_label(bars, fmt="%.3g"); a.set_title(col); a.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.show()

# Deliverables: download the three models (Colab only)
try:
    from google.colab import files
    for f in ["baseline_float32.tflite", "ptq_int8.tflite", "qat_int8.tflite"]:
        files.download(f)
except ImportError:
    print("Not running in Colab; the .tflite files are in the working folder.")
