# Lab 1: Real-Time Rotational Dynamics & Edge-AI Payload Safety System
# Code as written in the lab manual (cells extracted in order; printed output
# blocks removed). Needs phyphox_gyro_data.csv (exported from phyphox) in the
# working folder; the raw CSV is not included in this repository.
# !pip install -q tensorflow scikit-learn pandas numpy matplotlib
 
import numpy as np, pandas as pd, tensorflow as tf, os, json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, accuracy_score,
                              precision_recall_fscore_support, classification_report)
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
 
RNG = np.random.default_rng(42)

raw = pd.read_csv("phyphox_gyro_data (1).csv")
raw = raw.rename(columns={"gyro_x": "x", "gyro_y": "y", "gyro_z": "z"})
print(raw.shape)
raw.head()

df = raw[["time", "x", "y", "z"]].dropna().reset_index(drop=True)
df = df[(df["time"] >= df["time"].min()) & (df["time"] <= df["time"].max())]
SAMPLE_RATE = int(round(len(df) / df["time"].max()))
print(f"detected sample rate ~ {SAMPLE_RATE} Hz, duration {df['time'].max():.1f}s")
 
for col in ["x", "y", "z"]:
    df[col] = df[col].rolling(5, center=True, min_periods=1).mean()
df["mag"] = np.sqrt(df.x**2 + df.y**2 + df.z**2)
 
FALL_SEGMENTS = [(30.0, 38.0)]
 
def label_for_time(t):
    return 1 if any(s <= t <= e for s, e in FALL_SEGMENTS) else 0
 
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(df["time"], df["mag"], linewidth=0.6)
for s, e in FALL_SEGMENTS:
    ax.axvspan(s, e, color="red", alpha=0.15)
ax.set_xlabel("time (s)"); ax.set_ylabel("|gyro| (rad/s)")
ax.set_title("Signal magnitude with marked FALL segments (shaded)")
plt.tight_layout(); plt.show()

def make_windows(df, window_s=1.0, overlap=0.5, sr=100):
    win_len = int(window_s * sr)
    step = int(win_len * (1 - overlap))
    feats, labels = [], []
    for start in range(0, len(df) - win_len, step):
        w = df.iloc[start:start + win_len]
        row = {}
        for col in ["x", "y", "z", "mag"]:
            v = w[col].values
            row[f"{col}_mean"] = v.mean(); row[f"{col}_std"] = v.std()
            row[f"{col}_min"] = v.min();  row[f"{col}_max"] = v.max()
            row[f"{col}_rms"] = np.sqrt(np.mean(v**2)); row[f"{col}_range"] = v.max() - v.min()
        feats.append(row)
        mid_t = w["time"].values[len(w) // 2]
        labels.append(label_for_time(mid_t))
    return pd.DataFrame(feats), np.array(labels)
 
X, y = make_windows(df, sr=SAMPLE_RATE)
print(f"windows: {len(X)}  SAFE={sum(y==0)}  FALL={sum(y==1)}  features={X.shape[1]}")
X.head()

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
 
scaler = StandardScaler().fit(X_train)
Xtr_n, Xval_n, Xte_n = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)
 
class_weight = {0: 1.0, 1: float(sum(y_train == 0)) / max(sum(y_train == 1), 1)}
print("class_weight:", class_weight)
 
nn = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
nn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
early_stop = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
history = nn.fit(Xtr_n, y_train, validation_data=(Xval_n, y_val),
                  epochs=60, batch_size=8, verbose=0,
                  class_weight=class_weight, callbacks=[early_stop])
print("done, ", len(history.history["loss"]), "epochs run")

lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr_n, y_train)
dt = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42).fit(Xtr_n, y_train)
nn_pred = (nn.predict(Xte_n, verbose=0) > 0.5).astype(int).ravel()
 
results = {}
for name, pred in [("Logistic Regression", lr.predict(Xte_n)),
                    ("Decision Tree", dt.predict(Xte_n)),
                    ("Tiny Neural Net", nn_pred)]:
    acc = accuracy_score(y_test, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
    results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
 
pd.DataFrame(results).T.round(3)
 
fig, ax = plt.subplots(figsize=(5, 3))
names = list(results.keys())
ax.bar(names, [results[n]["recall"] for n in names], color=["#7F77DD", "#1D9E75", "#D85A30"])
ax.set_ylabel("FALL recall"); ax.set_ylim(0, 1.05)
ax.set_title("Model comparison — recall on FALL class")
plt.xticks(rotation=15); plt.tight_layout(); plt.show()

cm = confusion_matrix(y_test, nn_pred)
print(classification_report(y_test, nn_pred, target_names=["SAFE", "FALL"], zero_division=0))
 
fig, ax = plt.subplots(figsize=(3.5, 3.5))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13)
ax.set_xticks([0, 1]); ax.set_xticklabels(["SAFE", "FALL"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["SAFE", "FALL"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion matrix")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].plot(history.history["accuracy"], label="train acc")
axes[0].plot(history.history["val_accuracy"], label="val acc")
axes[0].set_title("Accuracy"); axes[0].legend()
axes[1].plot(history.history["loss"], label="train loss")
axes[1].plot(history.history["val_loss"], label="val loss")
axes[1].set_title("Loss"); axes[1].legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150); plt.show()

nn.save("model.keras")
scaler_json = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
               "feature_names": list(X.columns)}
with open("scaler.json", "w") as f:
    json.dump(scaler_json, f, indent=2)
print("saved model.keras + scaler.json")

converter = tf.lite.TFLiteConverter.from_keras_model(nn)
tflite_f32 = converter.convert()
with open("model_float32.tflite", "wb") as f:
    f.write(tflite_f32)
 
interpreter = tf.lite.Interpreter(model_content=tflite_f32)
interpreter.allocate_tensors()
inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
sample = Xte_n[:1].astype(np.float32)
interpreter.set_tensor(inp["index"], sample)
interpreter.invoke()
tflite_out = interpreter.get_tensor(out["index"])
keras_out = nn.predict(sample, verbose=0)
print("tflite float32 output:", tflite_out.ravel(), " keras output:", keras_out.ravel())

converter_dyn = tf.lite.TFLiteConverter.from_keras_model(nn)
converter_dyn.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_dyn = converter_dyn.convert()
with open("model_dynamic.tflite", "wb") as f:
    f.write(tflite_dyn)
 
def rep_data():
    for i in range(min(100, len(Xtr_n))):
        yield [Xtr_n[i:i+1].astype(np.float32)]
 
converter_int8 = tf.lite.TFLiteConverter.from_keras_model(nn)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = rep_data
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.int8
converter_int8.inference_output_type = tf.int8
tflite_int8 = converter_int8.convert()
with open("model_int8.tflite", "wb") as f:
    f.write(tflite_int8)
 
def tflite_accuracy_and_latency(tflite_bytes, X_np, y_np, quantized=False, in_scale=None, in_zp=None):
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    preds = []
    import time
    t0 = time.perf_counter()
    for i in range(len(X_np)):
        x = X_np[i:i+1].astype(np.float32)
        if quantized:
            s, zp = inp["quantization"]
            x = (x / s + zp).astype(inp["dtype"])
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        o = interp.get_tensor(out["index"])
        if quantized:
            s, zp = out["quantization"]
            o = (o.astype(np.float32) - zp) * s
        preds.append(int(o.ravel()[0] > 0.5))
    latency_ms = (time.perf_counter() - t0) / len(X_np) * 1000
    return accuracy_score(y_np, preds), latency_ms
 
rows = []
for name, path, quantized in [("float32", "model_float32.tflite", False),
                               ("dynamic", "model_dynamic.tflite", False),
                               ("int8", "model_int8.tflite", True)]:
    size_kb = os.path.getsize(path) / 1024
    acc, lat = tflite_accuracy_and_latency(open(path, "rb").read(), Xte_n, y_test, quantized=quantized)
    rows.append({"model": name, "size_kb": round(size_kb, 2), "accuracy": round(acc, 3), "latency_ms": round(lat, 3)})
 
comparison = pd.DataFrame(rows)
comparison

perm = permutation_importance(dt, Xte_n, y_test, n_repeats=20, random_state=42)
importances = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False).head(8)
 
fig, ax = plt.subplots(figsize=(6, 3.5))
importances.sort_values().plot.barh(ax=ax, color="#378ADD")
ax.set_xlabel("Importance (accuracy drop when shuffled)")
ax.set_title("Top features")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.show()
 
review = X_test.copy()
review["true"] = y_test
review["pred"] = nn_pred
review["correct"] = review["true"] == review["pred"]
print("Correct examples:")
print(review[review.correct].head(3)[["true", "pred"]])
print("\nIncorrect examples:")
print(review[~review.correct][["true", "pred"]])

def tflite_to_c_header(tflite_path, header_path, var_name="model_int8"):
    data = open(tflite_path, "rb").read()
    with open(header_path, "w") as f:
        f.write(f"// Auto-generated from {tflite_path}\n")
        f.write(f"unsigned int {var_name}_len = {len(data)};\n")
        f.write(f"alignas(8) const unsigned char {var_name}[] = {{\n")
        for i in range(0, len(data), 12):
            chunk = data[i:i+12]
            f.write("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
        f.write("};\n")
    print(f"wrote {header_path} ({len(data)} bytes -> {os.path.getsize(header_path)/1024:.1f} KB as text)")
 
tflite_to_c_header("model_int8.tflite", "model.h")

comparison.to_csv("size_latency_comparison.csv", index=False)
 
try:
    from google.colab import files
    for fn in ["phyphox_gyro_data.csv", "model.keras", "model_float32.tflite", "model_dynamic.tflite",
               "model_int8.tflite", "model.h", "scaler.json", "confusion_matrix.png",
               "training_curves.png", "feature_importance.png", "size_latency_comparison.csv"]:
        if os.path.exists(fn):
            files.download(fn)
except ImportError:
    print("Not running in Colab -- files are saved in the working directory instead of auto-downloading.")
