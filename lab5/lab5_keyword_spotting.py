import os, io, glob, base64, pickle, random, pathlib, subprocess, zipfile, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy.io import wavfile
from IPython.display import Audio, display, Javascript

import warnings; warnings.filterwarnings("ignore")
try:                                   # newer runtime name for the TFLite interpreter
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    Interpreter = tf.lite.Interpreter

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)
print("Packages imported ✔")

# 🎤 COLAB_ONLY — defines the browser recorder (runs only inside Google Colab)
RECORD_JS = '''
const sleep  = t => new Promise(r => setTimeout(r, t));
const b2text = blob => new Promise(r => { const fr = new FileReader();
                                          fr.onloadend = e => r(e.srcElement.result);
                                          fr.readAsDataURL(blob); });
var record = ms => new Promise(async resolve => {
  const stream   = await navigator.mediaDevices.getUserMedia({audio: true});
  const recorder = new MediaRecorder(stream);
  const chunks   = [];
  recorder.ondataavailable = e => chunks.push(e.data);
  recorder.start();
  await sleep(ms);
  recorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      resolve(await b2text(new Blob(chunks)));
  };
  recorder.stop();
});
'''

def get_audio(seconds=1.5, sample_rate=16000):
    # Record from the browser mic and return a float32 numpy array in [-1, 1].
    from google.colab.output import eval_js
    display(Javascript(RECORD_JS))
    print(f"🔴 Recording for {seconds} s — say your word NOW!")
    data_url = eval_js(f"record({int(seconds * 1000)})")
    raw = base64.b64decode(data_url.split(",")[1])
    with open("_tmp.webm", "wb") as f:
        f.write(raw)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "quiet", "-i", "_tmp.webm",
                    "-ac", "1", "-ar", str(sample_rate), "_tmp.wav"], check=True)
    sr, x = wavfile.read("_tmp.wav")
    x = x.astype(np.float32) / 32768.0           # int16 -> float in [-1, 1]
    print(f"✔ Got {len(x)} samples at {sr} Hz")
    return x

print("Recorder ready ✔")



DATA_DIR = pathlib.Path("data/mini_speech_commands")
URL = "http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"

if not DATA_DIR.exists():
    os.makedirs("data", exist_ok=True)
    print("Downloading (~180 MB)…")
    urllib.request.urlretrieve(URL, "data/mini_speech_commands.zip")
    with zipfile.ZipFile("data/mini_speech_commands.zip") as z:
        z.extractall("data")
    print("Done ✔")

ALL_WORDS = sorted(d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith("_"))
for w in ALL_WORDS:
    print(f"{w:>6}: {len(list((DATA_DIR / w).glob('*.wav')))} clips")

USE_MY_OWN_VOICE = False   # 👈 set True in Colab to record yourself

def load_wav(path):
    sr, x = wavfile.read(path)
    return x.astype(np.float32) / 32768.0

names = ["yes_loud", "yes_quiet", "no_loud", "no_quiet"]
samples = {}

if USE_MY_OWN_VOICE:
    for n in names:
        input(f"Press Enter, then say '{n.split('_')[0].upper()}' ({n.split('_')[1]}) …")
        samples[n] = get_audio(1.5)
else:
    yes_file = sorted((DATA_DIR / "yes").glob("*.wav"))[0]
    no_file  = sorted((DATA_DIR / "no").glob("*.wav"))[0]
    samples["yes_loud"]  = load_wav(yes_file)
    samples["yes_quiet"] = 0.15 * samples["yes_loud"]
    samples["no_loud"]   = load_wav(no_file)
    samples["no_quiet"]  = 0.15 * samples["no_loud"]

# Save as a pickle file (Python's way of serialising objects to disk)
with open("my_samples.pkl", "wb") as f:
    pickle.dump(samples, f)
with open("my_samples.pkl", "rb") as f:
    samples = pickle.load(f)

print("Each sample is just a NumPy array of amplitudes:")
print(samples["yes_loud"][:10], "… length =", len(samples["yes_loud"]))

# ▶️ Listen to the samples
for n in names:
    print(n); display(Audio(samples[n], rate=16000))

fig, axs = plt.subplots(2, 2, figsize=(12, 5), sharey=True)
for ax, n in zip(axs.ravel(), names):
    ax.plot(samples[n], lw=0.6)
    ax.set_title(n); ax.set_xlabel("sample index"); ax.set_ylabel("amplitude")
plt.tight_layout(); plt.show()

FS = 16000
fig, axs = plt.subplots(2, 2, figsize=(12, 5), sharey=True)
for ax, n in zip(axs.ravel(), names):
    x = samples[n]
    mag  = np.abs(np.fft.rfft(x))
    freq = np.fft.rfftfreq(len(x), d=1 / FS)
    ax.plot(freq, mag, lw=0.6)
    ax.set_title(f"FFT – {n}"); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("|X(f)|")
    ax.set_xlim(0, 4000)
plt.tight_layout(); plt.show()

FRAME_LEN, FRAME_STEP, FFT_LEN = 480, 320, 512
CLIP_LEN = 16000

def pad_or_crop(x, n=CLIP_LEN):
    x = x[:n]
    return np.pad(x, (0, n - len(x)))

def spectrogram(x):
    stft = tf.signal.stft(tf.constant(pad_or_crop(x), tf.float32),
                          frame_length=FRAME_LEN, frame_step=FRAME_STEP, fft_length=FFT_LEN)
    return tf.abs(stft).numpy()               # shape (49, 257)

fig, axs = plt.subplots(2, 2, figsize=(12, 6))
for ax, n in zip(axs.ravel(), names):
    S = spectrogram(samples[n])
    im = ax.imshow(np.log(S.T + 1e-6), origin="lower", aspect="auto",
                   extent=[0, 1, 0, FS / 2], cmap="magma")
    ax.set_title(f"Spectrogram – {n}"); ax.set_xlabel("time (s)"); ax.set_ylabel("Hz")
plt.tight_layout(); plt.show()
print("Spectrogram shape (frames, freq bins):", spectrogram(samples['yes_loud']).shape)

N_MELS, F_LOW, F_HIGH = 40, 20.0, 7600.0
MEL_MATRIX = tf.signal.linear_to_mel_weight_matrix(
    num_mel_bins=N_MELS, num_spectrogram_bins=FFT_LEN // 2 + 1,
    sample_rate=FS, lower_edge_hertz=F_LOW, upper_edge_hertz=F_HIGH)

def log_mel(x):
    # waveform (16000,) -> log-mel features (49, 40)
    x = tf.convert_to_tensor(x, tf.float32)
    stft = tf.signal.stft(x, FRAME_LEN, FRAME_STEP, FFT_LEN)
    mel  = tf.tensordot(tf.abs(stft) ** 2, MEL_MATRIX, 1)
    return tf.math.log(mel + 1e-6)

def mfcc(x, n=13):
    return tf.signal.mfccs_from_log_mel_spectrograms(log_mel(x))[..., :n]

fig, axs = plt.subplots(2, 4, figsize=(16, 6))
for i, n in enumerate(names):
    x = pad_or_crop(samples[n])
    axs[0, i].imshow(log_mel(x).numpy().T, origin="lower", aspect="auto", cmap="viridis")
    axs[0, i].set_title(f"log-mel – {n}"); axs[0, i].set_ylabel("mel bin")
    axs[1, i].imshow(mfcc(x).numpy().T, origin="lower", aspect="auto", cmap="coolwarm")
    axs[1, i].set_title(f"MFCC – {n}"); axs[1, i].set_ylabel("coefficient"); axs[1, i].set_xlabel("frame")
plt.tight_layout(); plt.show()

# ---------------- Application settings ----------------
WANTED_WORDS = "yes,no"                                  # 👈 change for your own application
LABELS = ["_silence_", "_unknown_"] + WANTED_WORDS.split(",")
NUM_LABELS = len(LABELS)

SILENCE_PERCENTAGE = 50      # silence clips to add, as % of the keyword clips
UNKNOWN_PERCENTAGE = 50      # unknown-word clips to add, as % of the keyword clips
VALIDATION_PERCENTAGE = 10
TESTING_PERCENTAGE = 10

# ---------------- Audio / feature settings ----------------
SAMPLE_RATE = 16000
CLIP_DURATION_MS = 1000
WINDOW_SIZE_MS, WINDOW_STRIDE_MS = 30, 20               # 480 / 320 samples
FEATURE_SHAPE = (49, N_MELS, 1)                          # (frames, mel bins, channels)

# ---------------- Training settings ----------------
BATCH_SIZE = 64
EPOCHS = 25
LEARNING_RATE = 1e-3

# ---------------- Output paths ----------------
MODELS_DIR = "models"; os.makedirs(MODELS_DIR, exist_ok=True)
CKPT_PATH        = f"{MODELS_DIR}/kws_best.keras"
FLOAT_TFLITE     = f"{MODELS_DIR}/kws_float.tflite"
INT8_TFLITE      = f"{MODELS_DIR}/kws_int8.tflite"
C_ARRAY_PATH     = f"{MODELS_DIR}/kws_model_data.cc"

print("Labels:", LABELS)

import hashlib

def which_set(path):
    speaker = os.path.basename(path).split("_nohash_")[0]
    h = int(hashlib.sha1(speaker.encode()).hexdigest(), 16) % 100
    if h < VALIDATION_PERCENTAGE:                          return "validation"
    if h < VALIDATION_PERCENTAGE + TESTING_PERCENTAGE:     return "testing"
    return "training"

wanted = WANTED_WORDS.split(",")
splits = {"training": [], "validation": [], "testing": []}
unknown_pool = {k: [] for k in splits}

for w in ALL_WORDS:
    for p in sorted(glob.glob(str(DATA_DIR / w / "*.wav"))):
        s = which_set(p)
        if w in wanted: splits[s].append((p, LABELS.index(w)))
        else:           unknown_pool[s].append((p, 1))

rng = random.Random(SEED)
for s in splits:
    n_kw = len(splits[s])
    rng.shuffle(unknown_pool[s])
    splits[s] += unknown_pool[s][: int(n_kw * UNKNOWN_PERCENTAGE / 100)]
    splits[s] += [(None, 0)] * int(n_kw * SILENCE_PERCENTAGE / 100)   # None = silence clip
    rng.shuffle(splits[s])

for s, items in splits.items():
    counts = np.bincount([l for _, l in items], minlength=NUM_LABELS)
    print(f"{s:>10}: {len(items):5d} clips  ", dict(zip(LABELS, counts)))

def load_clip(path):
    def silence():                                    # silence clip = very low-level noise
        return tf.random.normal([CLIP_LEN]) * tf.random.uniform([], 0.0, 0.01)
    def from_wav():
        audio, _ = tf.audio.decode_wav(tf.io.read_file(path), desired_channels=1)
        audio = tf.squeeze(audio, -1)[:CLIP_LEN]
        return tf.pad(audio, [[0, CLIP_LEN - tf.shape(audio)[0]]])
    x = tf.cond(tf.equal(path, ""), silence, from_wav)
    return tf.ensure_shape(x, [CLIP_LEN])

def augment(x):
    shift = tf.random.uniform([], -1600, 1600, dtype=tf.int32)   # ±100 ms
    x = tf.roll(x, shift, axis=0)
    noise_vol = tf.random.uniform([], 0.0, 0.05)
    x = x + noise_vol * tf.random.normal([CLIP_LEN]) * tf.cast(tf.random.uniform([]) < 0.8, tf.float32)
    x = x * tf.random.uniform([], 0.3, 1.2)                       # random gain: loud & quiet
    return tf.clip_by_value(x, -1.0, 1.0)

def make_dataset(items, training=False):
    paths  = [p if p else "" for p, _ in items]
    labels = [l for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training: ds = ds.shuffle(len(items), seed=SEED)
    def _map(p, l):
        x = load_clip(p)
        if training: x = augment(x)
        return tf.expand_dims(log_mel(x), -1), l
    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(splits["training"], training=True)
val_ds   = make_dataset(splits["validation"])
test_ds  = make_dataset(splits["testing"])

xb, yb = next(iter(train_ds))
print("Batch of features:", xb.shape, " labels:", yb.shape)

fig, axs = plt.subplots(1, 6, figsize=(18, 3))
for i, ax in enumerate(axs):
    ax.imshow(xb[i, ..., 0].numpy().T, origin="lower", aspect="auto")
    ax.set_title(LABELS[int(yb[i])]); ax.axis("off")
plt.show()

norm = tf.keras.layers.Normalization(axis=None)
norm.adapt(train_ds.map(lambda x, y: x).take(30))

def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=FEATURE_SHAPE),
        norm,
        tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(NUM_LABELS, activation="softmax"),
    ])

model = build_model()
model.summary()
n_params = model.count_params()
print(f"Parameters: {n_params:,}  → ~{n_params*4/1024:.1f} KB as float32, ~{n_params/1024:.1f} KB as int8")

model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(CKPT_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for k in ["loss", "accuracy"]:
    i = 0 if k == "loss" else 1
    ax[i].plot(history.history[k], label="train"); ax[i].plot(history.history["val_" + k], label="val")
    ax[i].set_title(k); ax[i].set_xlabel("epoch"); ax[i].legend()
plt.show()

model = tf.keras.models.load_model(CKPT_PATH)     # reload the best checkpoint
loss, acc = model.evaluate(test_ds, verbose=0)
print(f"Keras (float32) test accuracy: {acc*100:.2f}%")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=NUM_LABELS).numpy()

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(NUM_LABELS), LABELS, rotation=45); plt.yticks(range(NUM_LABELS), LABELS)
for i in range(NUM_LABELS):
    for j in range(NUM_LABELS):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
plt.xlabel("predicted"); plt.ylabel("true"); plt.title("Confusion matrix (test)")
plt.colorbar(); plt.show()

# Define alternative CNN architectures. All accept FEATURE_SHAPE and output NUM_LABELS classes.
def build_baseline_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=FEATURE_SHAPE),
        norm,
        tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(NUM_LABELS, activation="softmax"),
    ], name="baseline_cnn")


def build_deeper_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=FEATURE_SHAPE),
        norm,
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(NUM_LABELS, activation="softmax"),
    ], name="deeper_cnn")


def build_separable_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=FEATURE_SHAPE),
        norm,
        tf.keras.layers.SeparableConv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.SeparableConv2D(24, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.SeparableConv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(NUM_LABELS, activation="softmax"),
    ], name="separable_cnn")


def build_gap_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=FEATURE_SHAPE),
        norm,
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(24, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(NUM_LABELS, activation="softmax"),
    ], name="global_average_pooling_cnn")


CNN_BUILDERS = {
    "Baseline CNN": build_baseline_cnn,
    "Deeper CNN": build_deeper_cnn,
    "Separable CNN": build_separable_cnn,
    "Global Average Pooling CNN": build_gap_cnn,
}
print("Architectures:", ", ".join(CNN_BUILDERS.keys()))

# Use a smaller epoch cap for the comparison; EarlyStopping may stop sooner.
COMPARISON_EPOCHS = 15
comparison_results = []
trained_models = {}
trained_histories = {}

for model_name, builder in CNN_BUILDERS.items():
    print(f"\\n{'='*18} {model_name} {'='*18}")
    candidate = builder()
    candidate.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks_compare = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        )
    ]
    hist = candidate.fit(
        train_ds,
        validation_data=val_ds,
        epochs=COMPARISON_EPOCHS,
        callbacks=callbacks_compare,
        verbose=1,
    )
    test_loss, test_acc = candidate.evaluate(test_ds, verbose=0)
    best_val_acc = max(hist.history["val_accuracy"])
    params = candidate.count_params()
    comparison_results.append({
        "Model": model_name,
        "Test accuracy (%)": round(test_acc * 100, 2),
        "Best validation accuracy (%)": round(best_val_acc * 100, 2),
        "Parameters": params,
        "Approx. weights (KB, float32)": round(params * 4 / 1024, 1),
    })
    trained_models[model_name] = candidate
    trained_histories[model_name] = hist

comparison_df = __import__("pandas").DataFrame(comparison_results)
comparison_df = comparison_df.sort_values("Best validation accuracy (%)", ascending=False).reset_index(drop=True)
display(comparison_df)

# Visual comparison: test accuracy and model parameter count
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
axs[0].bar(comparison_df["Model"], comparison_df["Test accuracy (%)"])
axs[0].set_title("Test accuracy by CNN")
axs[0].set_ylabel("Accuracy (%)")
axs[0].tick_params(axis="x", rotation=25)
axs[1].bar(comparison_df["Model"], comparison_df["Parameters"])
axs[1].set_title("Parameter count by CNN")
axs[1].set_ylabel("Number of parameters")
axs[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()

# Select the highest test-accuracy model for the later TFLite conversion cells.
# For a rigorous final report, select using validation accuracy and use the test set only once.
best_model_name = comparison_df.iloc[0]["Model"]
model = trained_models[best_model_name]
history = trained_histories[best_model_name]
print(f"Selected model for the following TFLite section: {best_model_name}")
print(f"Parameters: {model.count_params():,}")

# 1) Float32 TFLite model (no quantization)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
float_tflite = converter.convert()
open(FLOAT_TFLITE, "wb").write(float_tflite)

# 2) Full-integer int8 TFLite model
def representative_dataset():
    for x, _ in make_dataset(splits["training"]).unbatch().take(300):
        yield [tf.expand_dims(x, 0)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8
int8_tflite = converter.convert()
open(INT8_TFLITE, "wb").write(int8_tflite)

f_kb, q_kb = len(float_tflite) / 1024, len(int8_tflite) / 1024
print(f"Float32 model: {f_kb:6.1f} KB")
print(f"Int8 model   : {q_kb:6.1f} KB   → {f_kb/q_kb:.1f}× smaller")

# Inspect the quantized model's input/output tensors
interp = Interpreter(model_content=int8_tflite)
for d in interp.get_input_details() + interp.get_output_details():
    print(f"{d['name'][:30]:30s} index={d['index']:<3} shape={d['shape']} dtype={d['dtype'].__name__}"
          f"  (scale, zero_point)={d['quantization']}")

def tflite_predict(model_bytes, features):
    # features: (N, 49, 40, 1) float32 → returns (N, NUM_LABELS) probabilities
    interp = Interpreter(model_content=model_bytes)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    probs = []
    for f in features:
        x = f[np.newaxis].astype(np.float32)
        if inp["dtype"] == np.int8:                                   # quantize input
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])[0]
        if out["dtype"] == np.int8:                                   # de-quantize output
            s, z = out["quantization"]
            y = (y.astype(np.float32) - z) * s
        probs.append(y)
    return np.array(probs)

X_test = np.concatenate([x.numpy() for x, _ in test_ds])
results = {}
for name, mb in [("Float32 TFLite", float_tflite), ("Int8 TFLite", int8_tflite)]:
    p = tflite_predict(mb, X_test)
    results[name] = (np.argmax(p, 1) == y_true).mean() * 100

print(f"{'Model':<16}{'Size (KB)':>10}{'Accuracy':>11}")
print(f"{'Float32 TFLite':<16}{f_kb:>10.1f}{results['Float32 TFLite']:>10.2f}%")
print(f"{'Int8 TFLite':<16}{q_kb:>10.1f}{results['Int8 TFLite']:>10.2f}%")

def extract_loudest_section(x, length=CLIP_LEN, hop=160):
    x = np.asarray(x, np.float32)
    if len(x) <= length:
        return pad_or_crop(x)
    energy = np.convolve(x ** 2, np.ones(length), mode="valid")[::hop]
    start = int(np.argmax(energy)) * hop
    return x[start:start + length]

def predict_word(x, model_bytes=int8_tflite, threshold=0.6, show=True):
    clip = extract_loudest_section(x)
    feat = log_mel(clip).numpy()[..., np.newaxis]
    p = tflite_predict(model_bytes, feat[np.newaxis])[0]
    k = int(np.argmax(p))
    label = LABELS[k] if p[k] >= threshold else "(not sure)"
    if show:
        fig, ax = plt.subplots(1, 2, figsize=(10, 2.5))
        ax[0].imshow(feat[..., 0].T, origin="lower", aspect="auto"); ax[0].set_title("log-mel of loudest 1 s")
        ax[1].barh(LABELS, p, color=["grey"] * 2 + ["tab:green", "tab:red"][: NUM_LABELS - 2])
        ax[1].set_xlim(0, 1); ax[1].set_title(f"Prediction: {label}  ({p[k]:.2f})")
        plt.tight_layout(); plt.show()
    return label, p

test_items = [(p, l) for p, l in splits["testing"] if p and LABELS[l] in wanted]
examples = [x for x in test_items if LABELS[x[1]] == "yes"][:4] + [x for x in test_items if LABELS[x[1]] == "no"][:4]

correct = 0
for p, l in examples:
    word = load_wav(p)
    long_clip = 0.005 * np.random.randn(40000).astype(np.float32)
    start = np.random.randint(0, 40000 - len(word))
    long_clip[start:start + len(word)] += word
    pred, _ = predict_word(long_clip, show=False)
    correct += pred == LABELS[l]
    print(f"true: {LABELS[l]:>4}   predicted: {pred}")
print(f"\n{correct}/{len(examples)} correct")
display(Audio(long_clip, rate=16000))

# 🎤 COLAB_ONLY
my_clip = get_audio(2.0)
display(Audio(my_clip, rate=16000))
label, probs = predict_word(my_clip)
print("Model heard:", label)

# Same output as the Unix command:  xxd -i models/kws_int8.tflite > models/kws_model_data.cc
def to_c_array(data, var="g_model"):
    lines = [", ".join(f"0x{b:02x}" for b in data[i:i + 12]) for i in range(0, len(data), 12)]
    return (f"// Auto-generated from {INT8_TFLITE}\n#include <cstdint>\n\n"
            f"alignas(16) const unsigned char {var}[] = {{\n  " + ",\n  ".join(lines) + "\n};\n"
            f"const int {var}_len = {len(data)};\n")

c_src = to_c_array(int8_tflite)
open(C_ARRAY_PATH, "w").write(c_src)
print(c_src[:400], "\n...\n", c_src[-120:])
print(f"C source size: {len(c_src)/1024:.1f} KB  (model bytes on flash: {len(int8_tflite)} B)")
