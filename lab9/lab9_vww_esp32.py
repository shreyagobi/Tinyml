import os, sys, subprocess, importlib
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

def ensure(import_name, pip_name=None):
    """Import a module, pip-installing it first if it is missing."""
    try:
        return importlib.import_module(import_name)
    except ImportError:
        print(f"Installing {pip_name or import_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or import_name])
        return importlib.import_module(import_name)

ensure("serial", "pyserial")
ensure("tflite", "tflite")
ensure("cv2", "opencv-python-headless")
ensure("tensorflow", "tensorflow")
ensure("pandas"); ensure("matplotlib"); ensure("numpy")

import time, hashlib, struct, shutil, base64, urllib.request, urllib.error
from pathlib import Path
from importlib import metadata
import numpy as np
import pandas as pd
import cv2
import serial
import tensorflow as tf
import matplotlib.pyplot as plt
from IPython.display import display, Javascript, Image

IN_COLAB = "google.colab" in sys.modules

def pkg_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"

print(f"Python        : {sys.version.split()[0]}")
print(f"TensorFlow    : {tf.__version__}")
print(f"OpenCV        : {cv2.__version__}")
print(f"NumPy         : {np.__version__}")
print(f"Pandas        : {pd.__version__}")
print(f"Matplotlib    : {plt.matplotlib.__version__}")
print(f"PySerial      : {serial.__version__}")
print(f"tflite reader : {pkg_version('tflite')}")
print(f"Running in Colab: {IN_COLAB}")

MODEL_DIR = Path("models")
CAPTURE_DIR = Path("captures")
OUTPUT_DIR = Path("outputs")
FIRMWARE_DIR = Path("esp32_firmware/person_detection_esp32")
for d in (MODEL_DIR, CAPTURE_DIR, OUTPUT_DIR, FIRMWARE_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL_URL = ("https://raw.githubusercontent.com/tensorflow/tflite-micro/main/"
             "tensorflow/lite/micro/models/person_detect.tflite")
MODEL_SHA256 = "808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d"
MODEL_PATH = MODEL_DIR / "person_detect.tflite"

def download_file(url, dest, attempts=3, timeout=60):
    last = None
    for i in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (lab9)"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            return
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            print(f"Download attempt {i}/{attempts} failed: {exc}")
            time.sleep(2 * i)
    raise RuntimeError(f"Could not download {url}: {last}")

if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
    print(f"Model already present: {MODEL_PATH}")
else:
    print(f"Downloading {MODEL_URL}")
    download_file(MODEL_URL, MODEL_PATH)

# ---- verify the downloaded file
ORIGINAL_MODEL_BYTES = MODEL_PATH.read_bytes()
assert len(ORIGINAL_MODEL_BYTES) > 10_000, "File is suspiciously small - download failed?"
assert ORIGINAL_MODEL_BYTES[4:8] == b"TFL3", "Not a TFLite flatbuffer (missing 'TFL3' identifier)"
sha = hashlib.sha256(ORIGINAL_MODEL_BYTES).hexdigest()

MODEL_SIZE_BYTES = len(ORIGINAL_MODEL_BYTES)
MODEL_SIZE_KB = MODEL_SIZE_BYTES / 1024
print(f"File          : {MODEL_PATH.resolve()}")
print(f"Model size    : {MODEL_SIZE_KB:.2f} KB  ({MODEL_SIZE_BYTES} bytes; 1 KB = 1024 bytes)")
print(f"SHA-256       : {sha}")
if sha == MODEL_SHA256:
    print("Integrity     : OK - matches the checksum recorded when this notebook was prepared")
else:
    print("Integrity     : WARNING - checksum differs from the recorded one.")
    print("                The upstream file may have changed. Section 4 will check shapes and types;")
    print("                do not continue unless those checks pass.")

def fix_bias_quantized_dimension(model_bytes):
    """Return (patched_bytes, patched_tensor_ids).

    Sets QuantizationParameters.quantized_dimension to 0 on tensors where it is out of
    range for the tensor's rank. Edits that one int32 field in place; nothing else changes.
    """
    import tflite
    buf = bytearray(model_bytes)
    model = tflite.Model.GetRootAsModel(buf, 0)
    patched = []
    for s in range(model.SubgraphsLength()):
        graph = model.Subgraphs(s)
        for i in range(graph.TensorsLength()):
            t = graph.Tensors(i)
            q = t.Quantization()
            if q is None or q.ScaleLength() <= 1:
                continue                                  # not per-channel
            if q.QuantizedDimension() < t.ShapeLength():
                continue                                  # valid already
            slot = q._tab.Offset(16)                      # vtable entry of field 6: quantized_dimension
            if slot == 0:
                continue
            struct.pack_into("<i", buf, q._tab.Pos + slot, 0)
            patched.append((s, i))
    return bytes(buf), patched

def new_interpreter(model_bytes):
    try:
        return tf.lite.Interpreter(model_content=model_bytes), "tf.lite.Interpreter (TensorFlow)"
    except AttributeError:                                # interpreter removed from TensorFlow
        litert = ensure("ai_edge_litert.interpreter", "ai-edge-litert")
        return litert.Interpreter(model_content=model_bytes), "ai_edge_litert.Interpreter (LiteRT)"

def load_interpreter(model_bytes):
    try:
        interp, backend = new_interpreter(model_bytes)
        interp.allocate_tensors()
        return interp, backend, model_bytes, []
    except (ValueError, RuntimeError) as exc:
        if "quantized_dimension" not in str(exc):
            raise
        print("Loader rejected the original metadata (quantized_dimension). Applying in-memory repair ...")
    patched_bytes, patched = fix_bias_quantized_dimension(model_bytes)
    interp, backend = new_interpreter(patched_bytes)
    interp.allocate_tensors()
    return interp, backend, patched_bytes, patched

INTERPRETER, BACKEND, LOADED_MODEL_BYTES, PATCHED_TENSORS = load_interpreter(ORIGINAL_MODEL_BYTES)
changed = sum(a != b for a, b in zip(ORIGINAL_MODEL_BYTES, LOADED_MODEL_BYTES))
print(f"Interpreter backend : {BACKEND}")
print(f"Tensors repaired    : {len(PATCHED_TENSORS)}   (bytes differing from the file: {changed})")
print("Interpreter created and tensors allocated.")

inp = INTERPRETER.get_input_details()[0]
out = INTERPRETER.get_output_details()[0]

INPUT_INDEX, OUTPUT_INDEX = inp["index"], out["index"]
INPUT_SCALE, INPUT_ZP = inp["quantization"]
OUTPUT_SCALE, OUTPUT_ZP = out["quantization"]
INPUT_ZP, OUTPUT_ZP = int(INPUT_ZP), int(OUTPUT_ZP)

# Class meaning comes from the TFLM person_detection example, not from tensor metadata.
PERSON_INDEX, NOT_PERSON_INDEX = 1, 0

def tensor_row(role, d):
    scale, zp = d["quantization"]
    return {"Tensor": role, "Name": d["name"], "Index": d["index"], "Shape": list(d["shape"]),
            "Dtype": np.dtype(d["dtype"]).name, "Scale": scale, "Zero point": zp}

display(pd.DataFrame([tensor_row("Input", inp), tensor_row("Output", out)]))
print("Input quantization parameters :", {k: np.asarray(v).tolist() for k, v in inp["quantization_parameters"].items()})
print("Output quantization parameters:", {k: np.asarray(v).tolist() for k, v in out["quantization_parameters"].items()})

try:
    print("Operators in the model        :", sorted({o["op_name"] for o in INTERPRETER._get_ops_details()}))
except Exception as exc:                                   # private API; informational only
    print("Operator list unavailable     :", exc)

real_min = (-128 - INPUT_ZP) * INPUT_SCALE
real_max = (127 - INPUT_ZP) * INPUT_SCALE
print(f"\nInput INT8 range -128..127 represents real values {real_min:.4f} .. {real_max:.4f}")
print(f"Output real value = (q - ({OUTPUT_ZP})) * {OUTPUT_SCALE:.8f}  ->  0.0 .. 1.0")
print(f"'Person' = output element {PERSON_INDEX}, 'not person' = element {NOT_PERSON_INDEX}")

# ---- hard checks: stop here rather than silently running a different model
assert list(inp["shape"]) == [1, 96, 96, 1], f"Unexpected input shape {inp['shape']}"
assert inp["dtype"] == np.int8, f"Unexpected input dtype {inp['dtype']}"
assert out["dtype"] == np.int8 and list(out["shape"]) == [1, 2], f"Unexpected output {out['shape']} {out['dtype']}"
print("\nModel matches the lab requirement: 96 x 96 x 1 grayscale, INT8 input, 2-class INT8 output.")

if IN_COLAB:
    from google.colab.output import eval_js
    from google.colab import files

def _require_colab():
    if not IN_COLAB:
        raise RuntimeError("Browser webcam capture uses Google Colab's JavaScript bridge. Run this notebook in Colab.")

JS_SNAPSHOT = r"""
async function vwwSnapshot(quality) {
  const div = document.createElement('div');
  const capture = document.createElement('button');
  capture.textContent = 'Capture';
  capture.style.cssText = 'font-size:16px;padding:6px 14px;margin:6px 0';
  div.appendChild(capture);
  const video = document.createElement('video');
  video.style.display = 'block';
  video.setAttribute('playsinline', '');
  video.muted = true;
  div.appendChild(video);
  document.body.appendChild(div);
  const stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
  video.srcObject = stream;
  await video.play();
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  await new Promise((resolve) => capture.onclick = resolve);
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  stream.getVideoTracks().forEach(t => t.stop());
  div.remove();
  return canvas.toDataURL('image/jpeg', quality);
}
"""

JS_STREAM = r"""
async function vwwStart(width, height) {
  if (window.vwwState) { vwwClose(); }
  const div = document.createElement('div');
  div.style.fontFamily = 'sans-serif';
  const video = document.createElement('video');
  video.style.display = 'block';
  video.style.maxWidth = '320px';
  video.setAttribute('playsinline', '');
  video.muted = true;
  const stopBtn = document.createElement('button');
  stopBtn.textContent = 'Stop capture';
  stopBtn.style.cssText = 'font-size:16px;padding:6px 14px;margin:6px 0';
  stopBtn.onclick = () => { window.vwwStop = true; };
  div.appendChild(video);
  div.appendChild(stopBtn);
  document.body.appendChild(div);
  const stream = await navigator.mediaDevices.getUserMedia(
      {video: {width: {ideal: width}, height: {ideal: height}}, audio: false});
  video.srcObject = stream;
  await video.play();
  window.vwwState = {div: div, video: video, stream: stream};
  window.vwwStop = false;
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  return [video.videoWidth, video.videoHeight];
}
function vwwGrab(quality) {
  const s = window.vwwState;
  if (!s || window.vwwStop) { return null; }
  const canvas = document.createElement('canvas');
  canvas.width = s.video.videoWidth;
  canvas.height = s.video.videoHeight;
  canvas.getContext('2d').drawImage(s.video, 0, 0);
  return canvas.toDataURL('image/jpeg', quality);
}
function vwwClose() {
  const s = window.vwwState;
  if (s) { s.stream.getVideoTracks().forEach(t => t.stop()); s.div.remove(); window.vwwState = null; }
}
"""

def data_url_to_bgr(data_url):
    """'data:image/jpeg;base64,...' -> BGR uint8 array (None if no data)."""
    if not data_url:
        return None
    jpg = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)

LAST_FRAME = None   # most recent captured BGR frame, reused by later sections

def capture_with_button(quality=0.9):
    """Live preview + Capture button. Returns one BGR frame."""
    global LAST_FRAME
    _require_colab()
    display(Javascript(JS_SNAPSHOT))
    try:
        data_url = eval_js(f"vwwSnapshot({quality})")
    except Exception as exc:
        raise RuntimeError("Camera capture failed. Allow camera access for this site in your browser "
                           f"and make sure no other app is using the camera. ({exc})") from exc
    LAST_FRAME = data_url_to_bgr(data_url)
    return LAST_FRAME

class Webcam:
    """Keeps the browser camera open so frames can be grabbed repeatedly."""
    def __init__(self, width=640, height=480, quality=0.85):
        self.width, self.height, self.quality = width, height, quality
        self.size = None

    def start(self):
        _require_colab()
        display(Javascript(JS_STREAM))
        try:
            self.size = tuple(eval_js(f"vwwStart({self.width}, {self.height})"))
        except Exception as exc:
            raise RuntimeError("Could not start the camera. Allow camera access for this site in your "
                               f"browser and close other apps using the camera. ({exc})") from exc
        return self

    def grab(self):
        """Next frame as BGR, or None once the 'Stop capture' button has been pressed."""
        global LAST_FRAME
        frame = data_url_to_bgr(eval_js(f"vwwGrab({self.quality})"))
        if frame is not None:
            LAST_FRAME = frame
        return frame

    def close(self):
        try:
            eval_js("vwwClose()")
        except Exception:
            pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

def grab_frames(n=4, interval_s=1.0):
    """Open the camera once and return n successive frames, interval_s apart."""
    frames = []
    with Webcam() as cam:
        for _ in range(n):
            time.sleep(interval_s)
            frame = cam.grab()
            if frame is None:
                break
            frames.append(frame)
    return frames

def show_bgr(img, title=""):
    plt.figure(figsize=(6, 4.5))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

def upload_image():
    """Fallback when the webcam is unavailable: upload a photo from your computer."""
    global LAST_FRAME
    _require_colab()
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No file uploaded")
    name, data = next(iter(uploaded.items()))
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"{name} is not a readable image")
    LAST_FRAME = img
    return img

frame = capture_with_button()
print(f"Captured frame: shape={frame.shape}, dtype={frame.dtype}  (OpenCV BGR order)")
show_bgr(frame, "Captured frame (laptop webcam)")

frames = grab_frames(n=4, interval_s=1.0)
print(f"Grabbed {len(frames)} frame(s)")
if frames:
    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 3.2))
    for ax, f, i in zip(np.atleast_1d(axes), frames, range(1, len(frames) + 1)):
        ax.imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); ax.set_title(f"Frame {i}"); ax.axis("off")
    plt.show()

# %%writefile vww_preprocess.py
"""Lab 9 - preprocessing and INT8 quantisation helpers (shared by notebook and host client).

Pipeline: camera frame (BGR) -> grayscale -> 96x96 -> INT8 using the model's own
input scale / zero-point.

Quantisation rule
-----------------
The model input is INT8 with quantisation parameters (scale, zero_point) read from
the model. The 8-bit pixel range [0, 255] is mapped linearly onto the real-value
range the INT8 input can represent,

    real_min = (-128 - zero_point) * scale
    real_max = ( 127 - zero_point) * scale
    real(p)  = real_min + p * (real_max - real_min) / 255

and then quantised with the standard rule  q = round(real / scale) + zero_point.
Algebraically this gives q = p - 128 for every (scale, zero_point), which is the
same mapping the TFLM person_detection example uses (pixel XOR 0x80). It is
computed from the model parameters rather than hard-coded, so a model with a
different zero-point would be handled correctly.
"""
from __future__ import annotations

import cv2
import numpy as np

INPUT_WIDTH = 96
INPUT_HEIGHT = 96
INPUT_BYTES = INPUT_WIDTH * INPUT_HEIGHT  # 9216
INT8_MIN, INT8_MAX = -128, 127
ASPECT_MODES = ("squash", "center_crop")


def to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR (OpenCV order), BGRA or already-gray frame to uint8 grayscale."""
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported frame shape {frame.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def resize_to_model(gray: np.ndarray, aspect_mode: str = "squash") -> np.ndarray:
    """Resize a grayscale image to exactly 96x96.

    squash       : resize the whole frame (aspect ratio is not preserved)
    center_crop  : crop the largest centred square first, then resize
    """
    if aspect_mode not in ASPECT_MODES:
        raise ValueError(f"aspect_mode must be one of {ASPECT_MODES}")
    if aspect_mode == "center_crop":
        h, w = gray.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        gray = gray[y0:y0 + side, x0:x0 + side]
    return cv2.resize(gray, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)


def quantize_uint8_to_int8(gray_u8: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Quantise uint8 pixels with the model's INT8 input parameters (see module docstring)."""
    real_min = (INT8_MIN - zero_point) * scale
    real_max = (INT8_MAX - zero_point) * scale
    real = real_min + gray_u8.astype(np.float64) * (real_max - real_min) / 255.0
    q = np.rint(real / scale) + zero_point
    return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int8)


def dequantize_int8(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """real = (q - zero_point) * scale"""
    return (q.astype(np.float32) - np.float32(zero_point)) * np.float32(scale)


def preprocess_frame(frame_bgr: np.ndarray, input_scale: float, input_zero_point: int,
                     aspect_mode: str = "squash"):
    """Full pipeline.

    Returns (model_input, gray96):
      model_input : int8 array shaped (1, 96, 96, 1), ready for the interpreter
      gray96      : uint8 array shaped (96, 96), for display
    """
    gray96 = resize_to_model(to_gray_uint8(frame_bgr), aspect_mode)
    q = quantize_uint8_to_int8(gray96, input_scale, input_zero_point)
    return q.reshape(1, INPUT_HEIGHT, INPUT_WIDTH, 1), gray96

import importlib, vww_preprocess
importlib.reload(vww_preprocess)
from vww_preprocess import preprocess_frame, quantize_uint8_to_int8, dequantize_int8, INPUT_BYTES

ASPECT_MODE = "squash"      # "squash" or "center_crop"

# Consistency check: the model-parameter-based quantiser must reproduce pixel - 128 for every pixel value.
pixels = np.arange(256, dtype=np.uint8)
reference = (pixels.astype(np.int16) - 128).astype(np.int8)
same = np.array_equal(quantize_uint8_to_int8(pixels, INPUT_SCALE, INPUT_ZP), reference)
print(f"Quantiser reproduces the TFLM pixel-128 mapping for all 256 values: {same}")
assert same, "Quantisation mismatch - check scale / zero-point"

def get_demo_frame():
    if LAST_FRAME is None:
        print("No frame captured yet - opening the camera ...")
        return capture_with_button()
    return LAST_FRAME

frame = get_demo_frame()
model_input, gray96 = preprocess_frame(frame, INPUT_SCALE, INPUT_ZP, ASPECT_MODE)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); axes[0].set_title(f"Original {frame.shape[1]}x{frame.shape[0]}")
axes[1].imshow(gray96, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); axes[1].set_title("96 x 96 grayscale (uint8)")
axes[2].imshow(model_input[0, :, :, 0], cmap="gray", vmin=-128, vmax=127, interpolation="nearest"); axes[2].set_title("Quantised INT8 model input")
for ax in axes: ax.axis("off")
plt.show()

info = {
    "Aspect mode": ASPECT_MODE,
    "Model input dtype": str(model_input.dtype),
    "Model input shape": model_input.shape,
    "Payload bytes (= 96*96)": model_input.nbytes,
    "INT8 min / max": (int(model_input.min()), int(model_input.max())),
    "Input scale / zero point": (INPUT_SCALE, INPUT_ZP),
    "First 8 values": model_input.reshape(-1)[:8].tolist(),
}
display(pd.DataFrame({"Preprocessed input": info.values()}, index=info.keys()))
assert model_input.dtype == np.int8 and model_input.shape == tuple(inp["shape"]) and model_input.nbytes == INPUT_BYTES

PERSON_THRESHOLD = 0.50          # detection threshold on the person probability (0..1)
HOST_INFERENCE_MS = []           # every timed host inference is appended here (used in section 13)

# One untimed warm-up invoke so the first measured run is not inflated by one-off setup.
INTERPRETER.set_tensor(INPUT_INDEX, np.zeros((1, 96, 96, 1), dtype=np.int8))
INTERPRETER.invoke()

def run_laptop_inference(frame_bgr, threshold=None, aspect_mode=None, record_time=True):
    """HOST-side inference on one BGR frame. Returns a dict with score, label and timing."""
    thr = PERSON_THRESHOLD if threshold is None else threshold
    model_input, gray96 = preprocess_frame(frame_bgr, INPUT_SCALE, INPUT_ZP, aspect_mode or ASPECT_MODE)
    INTERPRETER.set_tensor(INPUT_INDEX, model_input)
    t0 = time.perf_counter()
    INTERPRETER.invoke()
    inference_ms = (time.perf_counter() - t0) * 1000.0
    raw = INTERPRETER.get_tensor(OUTPUT_INDEX)[0]                    # INT8, shape (2,)
    probs = dequantize_int8(raw, OUTPUT_SCALE, OUTPUT_ZP)
    score = float(probs[PERSON_INDEX])
    is_person = score >= thr
    if record_time:
        HOST_INFERENCE_MS.append(inference_ms)
    return {"score": score, "not_person_score": float(probs[NOT_PERSON_INDEX]),
            "prob_sum": float(probs.sum()), "raw_int8": raw.tolist(),
            "is_person": is_person, "label": "Person" if is_person else "No Person",
            "threshold": thr, "inference_ms": inference_ms,
            "gray96": gray96, "model_input": model_input}

def print_result(res):
    print("[HOST / laptop-side TFLite inference - not ESP32]")
    print(f"  Decision        : {res['label']}")
    print(f"  Person score    : {res['score']:.4f}   (threshold {res['threshold']:.2f})")
    print(f"  Raw INT8 output : {res['raw_int8']}  (index {PERSON_INDEX} = person)")
    print(f"  Inference time  : {res['inference_ms']:.2f} ms (interpreter.invoke only)")
    if abs(res["prob_sum"] - 1.0) > 0.05:
        print(f"  WARNING: output probabilities sum to {res['prob_sum']:.3f}, expected about 1.0")

frame = get_demo_frame()
result = run_laptop_inference(frame)
print_result(result)
show_bgr(frame, f"{result['label']}  (person score {result['score']:.3f})")

def compose_view(frame_bgr, gray96, res, view_h=360):
    scale = view_h / frame_bgr.shape[0]
    big = cv2.resize(frame_bgr, (int(frame_bgr.shape[1] * scale), view_h))
    colour = (0, 170, 0) if res["is_person"] else (0, 0, 220)
    cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), colour, 4)
    cv2.putText(big, f"{res['label']}  score={res['score']:.2f}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    cv2.putText(big, f"HOST inference {res['inference_ms']:.1f} ms", (12, view_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    side = np.full((view_h, view_h // 2, 3), 255, np.uint8)
    thumb = cv2.cvtColor(cv2.resize(gray96, (view_h // 2, view_h // 2), interpolation=cv2.INTER_NEAREST),
                         cv2.COLOR_GRAY2BGR)
    side[: view_h // 2] = thumb
    cv2.putText(side, "model input", (8, view_h // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return np.hstack([big, side])

def _as_image(view_bgr):
    ok, jpg = cv2.imencode(".jpg", view_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Image(data=jpg.tobytes())

def run_live_detection(max_frames=300, max_seconds=120, target_fps=4, threshold=None):
    """Live host-side detection. Returns a DataFrame with one row per processed frame."""
    rows, handle = [], None
    t_start = time.perf_counter()
    cam = Webcam().start()
    try:
        while len(rows) < max_frames and (time.perf_counter() - t_start) < max_seconds:
            t_loop = time.perf_counter()
            frame = cam.grab()
            if frame is None:                      # Stop button pressed
                print("Stopped by user.")
                break
            res = run_laptop_inference(frame, threshold=threshold)
            image = _as_image(compose_view(frame, res["gray96"], res))
            if handle is None:
                handle = display(image, display_id=True)
            else:
                handle.update(image)
            rows.append({"t_s": round(time.perf_counter() - t_start, 3), "score": res["score"],
                         "label": res["label"], "inference_ms": res["inference_ms"]})
            time.sleep(max(0.0, 1.0 / target_fps - (time.perf_counter() - t_loop)))
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cam.close()
    log = pd.DataFrame(rows)
    if len(log):
        print(f"Processed {len(log)} frames in {log['t_s'].iloc[-1]:.1f} s. "
              f"Mean HOST inference {log['inference_ms'].mean():.2f} ms. "
              f"'Person' in {(log['label'] == 'Person').mean() * 100:.0f} % of frames.")
    return log

LIVE_LOG = run_live_detection(max_frames=300, max_seconds=120, target_fps=4)

SCENE_DEFS = [
    (1,  "Person near camera",                                         "Person"),
    (2,  "Person far from camera",                                     "Person"),
    (3,  "Partially visible person",                                   "Person"),
    (4,  "Empty room",                                                 "No Person"),
    (5,  "Photograph of a person (no real person in front of camera)", "No Person"),
    (6,  "Person in low light",                                        "Person"),
    (7,  "Multiple people",                                            "Person"),
    (8,  "Person sitting",                                             "Person"),
    (9,  "Furniture / background without a person",                    "No Person"),
    (10, "Empty room under changing lighting",                         "No Person"),
]

if "scene_df" not in globals():
    scene_df = pd.DataFrame({
        "Scene":          [s[0] for s in SCENE_DEFS],
        "Description":    [s[1] for s in SCENE_DEFS],
        "Ground Truth":   [s[2] for s in SCENE_DEFS],
        "Predicted":      pd.Series([None] * 10, dtype=object),
        "Person Score":   np.nan,
        "Correct":        pd.Series([None] * 10, dtype=object),
        "Observations":   "",
        "Inference (ms)": np.nan,
        "Image File":     pd.Series([None] * 10, dtype=object),
    })
else:
    print("scene_df already exists - keeping recorded results.")

def _row(n):
    idx = scene_df.index[scene_df["Scene"] == n]
    if len(idx) != 1:
        raise ValueError(f"Scene number must be 1..10, got {n}")
    return idx[0]

def set_ground_truth(n, value):
    assert value in ("Person", "No Person")
    scene_df.at[_row(n), "Ground Truth"] = value

def set_observation(n, text):
    scene_df.at[_row(n), "Observations"] = text

def record_scene(n, frame_bgr, observations=""):
    res = run_laptop_inference(frame_bgr)
    path = CAPTURE_DIR / f"scene_{n:02d}.jpg"
    cv2.imwrite(str(path), frame_bgr)
    i = _row(n)
    scene_df.at[i, "Predicted"] = res["label"]
    scene_df.at[i, "Person Score"] = round(res["score"], 4)
    scene_df.at[i, "Correct"] = bool(res["label"] == scene_df.at[i, "Ground Truth"])
    scene_df.at[i, "Inference (ms)"] = round(res["inference_ms"], 3)
    scene_df.at[i, "Image File"] = str(path)
    if observations:
        scene_df.at[i, "Observations"] = observations
    return res

def apply_threshold(new_threshold):
    """Re-label every recorded scene from its stored score (no new inference needed)."""
    global PERSON_THRESHOLD
    PERSON_THRESHOLD = new_threshold
    for i in scene_df.index[scene_df["Person Score"].notna()]:
        label = "Person" if scene_df.at[i, "Person Score"] >= new_threshold else "No Person"
        scene_df.at[i, "Predicted"] = label
        scene_df.at[i, "Correct"] = bool(label == scene_df.at[i, "Ground Truth"])
    print(f"Threshold set to {new_threshold:.2f}; recorded scenes re-labelled.")

def save_scene_table(path=OUTPUT_DIR / "lab9_scene_results.csv", download=False):
    scene_df.to_csv(path, index=False)
    print(f"Saved {path}")
    if download and IN_COLAB:
        files.download(str(path))

display(scene_df)

SCENE_NUMBER = 10
SOURCE = "webcam"          # "webcam" (Capture button) or "upload" (image file)
OBSERVATIONS = ""          # optional note, e.g. "backlit by window"

img = capture_with_button() if SOURCE == "webcam" else upload_image()
res = record_scene(SCENE_NUMBER, img, OBSERVATIONS)
row = scene_df.loc[_row(SCENE_NUMBER)]
print(f"Scene {SCENE_NUMBER}: {row['Description']}")
print(f"Ground truth: {row['Ground Truth']}   Predicted: {row['Predicted']}   "
      f"Score: {row['Person Score']:.4f}   Correct: {row['Correct']}   (HOST inference {row['Inference (ms)']:.2f} ms)")
show_bgr(img, f"Scene {SCENE_NUMBER} - predicted {row['Predicted']} ({row['Person Score']:.3f})")
display(scene_df)

save_scene_table(download=True)

def compute_metrics(df):
    done = df[df["Predicted"].notna()]
    n = len(done)
    if n == 0:
        print("No scenes recorded yet - run section 9 first.")
        return None
    gt, pr = done["Ground Truth"], done["Predicted"]
    tp = int(((gt == "Person") & (pr == "Person")).sum())
    fn = int(((gt == "Person") & (pr == "No Person")).sum())
    fp = int(((gt == "No Person") & (pr == "Person")).sum())
    tn = int(((gt == "No Person") & (pr == "No Person")).sum())
    div = lambda a, b: a / b if b else float("nan")
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * precision * recall, precision + recall) if not (np.isnan(precision) or np.isnan(recall)) else float("nan")
    return {"total_scenes": len(df), "evaluated": n, "correct": tp + tn, "incorrect": fp + fn,
            "accuracy": div(tp + tn, n), "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}

METRICS = compute_metrics(scene_df)
if METRICS:
    fmt = lambda v: "undefined (division by zero)" if np.isnan(v) else f"{v:.3f}"
    print(f"Total test scenes      : {METRICS['total_scenes']}  (evaluated so far: {METRICS['evaluated']})")
    print(f"Correct predictions    : {METRICS['correct']}")
    print(f"Incorrect predictions  : {METRICS['incorrect']}")
    print(f"Accuracy               : {fmt(METRICS['accuracy'])}")
    print(f"Precision (Person)     : {fmt(METRICS['precision'])}")
    print(f"Recall (Person)        : {fmt(METRICS['recall'])}")
    print(f"F1-score (Person)      : {fmt(METRICS['f1'])}")

    cm = pd.DataFrame([[METRICS["tp"], METRICS["fn"]], [METRICS["fp"], METRICS["tn"]]],
                      index=["Actual: Person", "Actual: No Person"],
                      columns=["Predicted: Person", "Predicted: No Person"])
    display(cm)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks([0, 1], cm.columns, rotation=20); ax.set_yticks([0, 1], cm.index)
    for (r, c), v in np.ndenumerate(cm.values):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=16)
    ax.set_title("Confusion matrix (host-side)")
    plt.tight_layout(); plt.show()

# %%writefile vww_serial.py
"""Lab 9 - host-side serial protocol (v1) for the ESP32 person-detection firmware.

Must stay identical to person_detection_esp32.ino.

Request  host -> ESP32 (binary, little-endian)
    A5 5A | CMD(1) | SEQ(2) | LEN(2) | PAYLOAD(LEN) | CRC16(2)
    CMD 0x01 INFER (LEN = 9216, payload = 96x96 int8 pixels, row-major)
    CMD 0x02 INFO  (LEN = 0)
    CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over CMD..PAYLOAD

Response ESP32 -> host (ASCII line)
    $VWW,seq,status,person_q,notperson_q,score_milli,decision,infer_us*HH
    $INFO,seq,model_bytes,arena_alloc,arena_used,in_scale_e8,in_zp,out_scale_e8,out_zp,person_index,threshold_milli*HH
    HH = XOR of the characters between '$' and '*' (2 hex digits)
    Lines not starting with '$' are device log lines and are ignored.
"""
from __future__ import annotations

import struct
import time

import numpy as np

try:
    import serial  # pyserial
    from serial.tools import list_ports
except ImportError as exc:  # pragma: no cover
    raise ImportError("pyserial is required: pip install pyserial") from exc

SYNC0, SYNC1 = 0xA5, 0x5A
CMD_INFER, CMD_INFO = 0x01, 0x02
FRAME_BYTES = 96 * 96  # 9216
DEFAULT_BAUD = 921600

STATUS_OK = 0
STATUS_NAMES = {0: "OK", 1: "BAD_CRC", 2: "BAD_LEN", 3: "RX_TIMEOUT",
                4: "INVOKE_FAILED", 5: "NOT_READY", 6: "BAD_CMD"}
RETRYABLE_STATUSES = {1, 3}  # BAD_CRC, RX_TIMEOUT: the frame was damaged, resend it


class ESP32Error(Exception):
    """Base class for ESP32 link errors."""


class ESP32Timeout(ESP32Error):
    """No valid response before the timeout."""


class ESP32ProtocolError(ESP32Error):
    """A response line was malformed or failed its checksum."""


class ESP32DeviceError(ESP32Error):
    """The ESP32 answered with a non-zero status code."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"ESP32 returned status {status} ({STATUS_NAMES.get(status, 'UNKNOWN')})")


# ---------------------------------------------------------------- checksums
def _make_crc_table():
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
        table.append(crc)
    return table


_CRC_TABLE = _make_crc_table()


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE. Known-answer: crc16_ccitt(b'123456789') == 0x29B1."""
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[((crc >> 8) ^ b) & 0xFF]
    return crc


def xor_checksum(text: str) -> int:
    value = 0
    for ch in text.encode("ascii"):
        value ^= ch
    return value


# ------------------------------------------------------------------ framing
def build_frame(cmd: int, seq: int, payload: bytes = b"") -> bytes:
    """Build a request frame (sync + header + payload + CRC)."""
    if not 0 < seq <= 0xFFFF:
        raise ValueError("seq must be in 1..65535 (0 is reserved for 'unknown')")
    body = struct.pack("<BHH", cmd, seq, len(payload)) + payload
    return bytes((SYNC0, SYNC1)) + body + struct.pack("<H", crc16_ccitt(body))


def describe_frame_layout() -> list[tuple[str, int, int]]:
    """(field, offset, size) for an INFER frame, derived from the constants above."""
    layout, offset = [], 0
    for name, size in (("sync", 2), ("cmd", 1), ("seq", 2), ("len", 2),
                       ("payload", FRAME_BYTES), ("crc16", 2)):
        layout.append((name, offset, size))
        offset += size
    return layout


def parse_response_line(line: str) -> dict:
    """Parse and verify one '$...*HH' response line."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        raise ESP32ProtocolError(f"not a response line: {line!r}")
    body, _, cs_text = line[1:].rpartition("*")
    try:
        received = int(cs_text, 16)
    except ValueError as exc:
        raise ESP32ProtocolError(f"bad checksum field in {line!r}") from exc
    if received != xor_checksum(body):
        raise ESP32ProtocolError(f"checksum mismatch in {line!r}")
    f = body.split(",")
    try:
        if f[0] == "VWW" and len(f) == 8:
            return {"tag": "VWW", "seq": int(f[1]), "status": int(f[2]),
                    "person_q": int(f[3]), "notperson_q": int(f[4]),
                    "score_milli": int(f[5]), "decision": int(f[6]), "infer_us": int(f[7])}
        if f[0] == "INFO" and len(f) == 11:
            return {"tag": "INFO", "seq": int(f[1]), "status": 0,
                    "model_bytes": int(f[2]), "arena_alloc": int(f[3]),
                    "arena_used": int(f[4]), "in_scale_e8": int(f[5]), "in_zp": int(f[6]),
                    "out_scale_e8": int(f[7]), "out_zp": int(f[8]),
                    "person_index": int(f[9]), "threshold_milli": int(f[10])}
    except ValueError as exc:
        raise ESP32ProtocolError(f"non-numeric field in {line!r}") from exc
    raise ESP32ProtocolError(f"unknown response layout: {line!r}")


def list_serial_ports() -> list[str]:
    """Serial ports visible to THIS Python process (a Colab VM cannot see your laptop's ports)."""
    return [f"{p.device} - {p.description}" for p in list_ports.comports()]


# --------------------------------------------------------------------- link
class ESP32Link:
    """Request/response link to the ESP32 firmware."""

    def __init__(self, port: str, baud: int = DEFAULT_BAUD, timeout_s: float = 3.0,
                 boot_delay_s: float = 2.0, retries: int = 2):
        self.port, self.baud = port, baud
        self.timeout_s, self.boot_delay_s, self.retries = timeout_s, boot_delay_s, retries
        self.device_log: list[str] = []
        self._ser = None
        self._seq = 0

    # -- lifecycle
    def open(self):
        self._ser = serial.Serial(self.port, self.baud, timeout=0.05, write_timeout=self.timeout_s)
        time.sleep(self.boot_delay_s)  # many boards auto-reset when the port opens
        self._ser.reset_input_buffer()
        return self

    def close(self):
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # -- internals
    def _next_seq(self) -> int:
        self._seq = self._seq % 0xFFFF + 1  # 1..65535, never 0
        return self._seq

    def _read_response(self, tag: str, seq: int, timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        buf = bytearray()
        while time.monotonic() < deadline:
            chunk = self._ser.read(self._ser.in_waiting or 1)
            if chunk:
                buf += chunk
            while b"\n" in buf:
                raw, _, rest = bytes(buf).partition(b"\n")
                buf = bytearray(rest)
                text = raw.decode("ascii", errors="replace").strip()
                if not text:
                    continue
                if not text.startswith("$"):
                    self.device_log.append(text)
                    continue
                msg = parse_response_line(text)
                is_ours = msg["tag"] == tag and msg["seq"] == seq
                is_unaddressed_error = msg["tag"] == "VWW" and msg["seq"] == 0 and msg["status"] != 0
                if is_ours or is_unaddressed_error:
                    return msg
                self.device_log.append(f"(discarded stale response) {text}")
        raise ESP32Timeout(f"no '{tag}' response for seq {seq} within {timeout_s:.1f} s")

    def _require_open(self):
        if self._ser is None:
            raise ESP32Error("link is not open; call open() or use 'with ESP32Link(...)'")

    # -- public API
    def request_info(self) -> dict:
        """Ask the firmware for model size, arena usage, quantisation parameters and threshold."""
        self._require_open()
        last_exc: Exception | None = None
        for _ in range(self.retries + 1):
            seq = self._next_seq()
            try:
                self._ser.reset_input_buffer()
                self._ser.write(build_frame(CMD_INFO, seq))
                self._ser.flush()
                msg = self._read_response("INFO", seq, self.timeout_s)
            except (ESP32Timeout, ESP32ProtocolError) as exc:
                last_exc = exc
                continue
            if msg["tag"] == "VWW":  # error reply
                if msg["status"] in RETRYABLE_STATUSES:
                    last_exc = ESP32DeviceError(msg["status"])
                    continue
                raise ESP32DeviceError(msg["status"])
            return msg
        raise last_exc  # type: ignore[misc]

    def infer(self, model_input: np.ndarray) -> dict:
        """Send one quantised 96x96 int8 image and return the parsed ESP32 result."""
        self._require_open()
        payload = np.ascontiguousarray(model_input, dtype=np.int8).reshape(-1).tobytes()
        if len(payload) != FRAME_BYTES:
            raise ValueError(f"expected {FRAME_BYTES} bytes, got {len(payload)}")
        last_exc: Exception | None = None
        for _ in range(self.retries + 1):
            seq = self._next_seq()
            t0 = time.perf_counter()
            try:
                self._ser.reset_input_buffer()
                self._ser.write(build_frame(CMD_INFER, seq, payload))
                self._ser.flush()
                msg = self._read_response("VWW", seq, self.timeout_s)
            except (ESP32Timeout, ESP32ProtocolError) as exc:
                last_exc = exc
                continue
            round_trip_ms = (time.perf_counter() - t0) * 1000.0
            if msg["status"] == STATUS_OK:
                return {"seq": seq, "person_q": msg["person_q"], "notperson_q": msg["notperson_q"],
                        "person_score": msg["score_milli"] / 1000.0,
                        "esp32_decision": bool(msg["decision"]),
                        "esp32_infer_ms": msg["infer_us"] / 1000.0,
                        "round_trip_ms": round_trip_ms}
            if msg["status"] in RETRYABLE_STATUSES:
                last_exc = ESP32DeviceError(msg["status"])
                continue
            raise ESP32DeviceError(msg["status"])
        raise last_exc  # type: ignore[misc]

import importlib, vww_serial
importlib.reload(vww_serial)
from vww_serial import (ESP32Link, ESP32Error, ESP32Timeout, ESP32ProtocolError, ESP32DeviceError,
                        crc16_ccitt, build_frame, describe_frame_layout, list_serial_ports,
                        FRAME_BYTES, DEFAULT_BAUD, CMD_INFER)

# ---- configuration (COM port and baud rate are yours to set)
SERIAL_PORT = "COM3"            # Windows: COM3 ...  Linux: /dev/ttyUSB0  macOS: /dev/cu.usbserial-XXXX
SERIAL_BAUD = DEFAULT_BAUD      # 921600; must equal kBaudRate in the firmware (115200 is a safe fallback)
SERIAL_TIMEOUT_S = 3.0
ESP32_THRESHOLD = PERSON_THRESHOLD   # must equal kPersonThresholdMilli / 1000 in the firmware

# ---- offline self-checks (pure computation, no hardware involved)
assert crc16_ccitt(b"123456789") == 0x29B1, "CRC-16/CCITT-FALSE known-answer test failed"
assert FRAME_BYTES == INPUT_BYTES == 9216
layout = pd.DataFrame(describe_frame_layout(), columns=["Field", "Offset", "Bytes"])
display(layout)
total = int(layout["Bytes"].sum())
print(f"One INFER request = {total} bytes. Theoretical minimum wire time at {SERIAL_BAUD} baud "
      f"(8N1, 10 bits/byte): {total * 10 / SERIAL_BAUD * 1000:.0f} ms")
print("Serial ports visible to this Python process:", list_serial_ports() or "none (expected in Colab)")

RUN_ESP32_TEST = False

if RUN_ESP32_TEST:
    frame = get_demo_frame()
    with ESP32Link(SERIAL_PORT, SERIAL_BAUD, timeout_s=SERIAL_TIMEOUT_S) as link:
        info = link.request_info()
        print("ESP32 INFO:", info)
        host_scale_e8 = round(INPUT_SCALE * 1e8)
        if info["in_zp"] != INPUT_ZP or abs(info["in_scale_e8"] - host_scale_e8) > 2:
            print("WARNING: input quantisation differs between host model and firmware model!")
        if abs(info["threshold_milli"] / 1000 - ESP32_THRESHOLD) > 1e-9:
            print("NOTE: firmware threshold differs from ESP32_THRESHOLD; decisions can disagree.")
        q, _ = preprocess_frame(frame, info["in_scale_e8"] / 1e8, info["in_zp"], ASPECT_MODE)
        esp = link.infer(q)
    host = run_laptop_inference(frame, record_time=False)
    print(f"HOST  : score={host['score']:.4f}  {host['label']}  {host['inference_ms']:.2f} ms")
    print(f"ESP32 : score={esp['person_score']:.4f}  {'Person' if esp['esp32_decision'] else 'No Person'}  "
          f"{esp['esp32_infer_ms']:.2f} ms on-device, {esp['round_trip_ms']:.1f} ms round trip")
    print("Device log lines:", link.device_log[-5:])
else:
    print("ESP32 test skipped (RUN_ESP32_TEST = False). No serial port was opened.")

# %%writefile esp32_host_client.py
"""Lab 9 - run on the LAPTOP (not in Colab): local webcam -> ESP32 over a serial port.

    python esp32_host_client.py --port COM3
    python esp32_host_client.py --port /dev/ttyUSB0 --baud 115200 --no-gui --max-frames 50

Requires: opencv-python, numpy, pyserial and the two modules vww_preprocess.py /
vww_serial.py in the same folder. The firmware (person_detection_esp32.ino) must be
flashed with the same baud rate (kBaudRate). Quantisation parameters and the decision
threshold are read from the ESP32 itself via the INFO command.

Status: written but not yet run against real hardware.
"""
import argparse
import csv
import sys
import time

import cv2

from vww_preprocess import preprocess_frame
from vww_serial import (DEFAULT_BAUD, ESP32Error, ESP32Link, list_serial_ports)


def parse_args():
    ap = argparse.ArgumentParser(description="Webcam -> ESP32 person detection client")
    ap.add_argument("--port", help="serial port, e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="must match kBaudRate in the firmware")
    ap.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    ap.add_argument("--timeout", type=float, default=3.0, help="response timeout in seconds")
    ap.add_argument("--aspect-mode", choices=("squash", "center_crop"), default="squash")
    ap.add_argument("--no-gui", action="store_true", help="do not open a preview window")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until 'q')")
    ap.add_argument("--log-csv", default="", help="optional CSV file for per-frame results")
    ap.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.list_ports:
        print("\n".join(list_serial_ports()) or "No serial ports found")
        return 0
    if not args.port:
        print("--port is required (use --list-ports to see candidates)")
        return 2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return 1

    writer = None
    log_file = None
    if args.log_csv:
        log_file = open(args.log_csv, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["time_s", "seq", "person_score", "esp32_decision", "esp32_infer_ms", "round_trip_ms"])

    try:
        with ESP32Link(args.port, args.baud, timeout_s=args.timeout) as link:
            info = link.request_info()
            scale, zp = info["in_scale_e8"] / 1e8, info["in_zp"]
            print(f"ESP32 model bytes   : {info['model_bytes']}")
            print(f"ESP32 arena used    : {info['arena_used']} of {info['arena_alloc']} bytes")
            print(f"ESP32 input quant   : scale={scale:.8f} zero_point={zp}")
            print(f"ESP32 threshold     : {info['threshold_milli'] / 1000:.3f}")
            start, n = time.time(), 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed")
                    return 1
                model_input, gray96 = preprocess_frame(frame, scale, zp, args.aspect_mode)
                try:
                    r = link.infer(model_input)
                except ESP32Error as exc:
                    print(f"[error] {exc}")
                    continue
                n += 1
                label = "PERSON" if r["esp32_decision"] else "no person"
                print(f"[ESP32] seq={r['seq']} score={r['person_score']:.3f} {label} "
                      f"esp32_infer={r['esp32_infer_ms']:.1f} ms round_trip={r['round_trip_ms']:.1f} ms")
                if writer:
                    writer.writerow([f"{time.time() - start:.3f}", r["seq"], r["person_score"],
                                     int(r["esp32_decision"]), r["esp32_infer_ms"], r["round_trip_ms"]])
                if not args.no_gui:
                    view = frame.copy()
                    cv2.putText(view, f"ESP32: {label} {r['person_score']:.2f}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 200, 0) if r["esp32_decision"] else (0, 0, 220), 2)
                    cv2.imshow("Lab 9 - ESP32 person detection (q to quit)", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if args.max_frames and n >= args.max_frames:
                    break
    except ESP32Error as exc:
        print(f"ESP32 link error: {exc}")
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        if log_file:
            log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

def model_to_c_header(model_path, header_path, array_name="g_person_detect_model_data"):
    data = Path(model_path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    body = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) for i in range(0, len(data), 12))
    text = (f"// Generated from {Path(model_path).name}  sha256={digest}\n"
            f"// Include this header from exactly one .cpp/.ino file.\n"
            f"#pragma once\n\n"
            f"alignas(8) const unsigned char {array_name}[] = {{\n{body}\n}};\n"
            f"const unsigned int {array_name}_len = {len(data)};\n")
    Path(header_path).write_text(text)
    return len(data), digest

n_bytes, digest = model_to_c_header(MODEL_PATH, FIRMWARE_DIR / "person_detect_model_data.h")
header = FIRMWARE_DIR / "person_detect_model_data.h"
print(f"Wrote {header}  ({header.stat().st_size / 1024:.0f} KB of source text)")
print(f"Array length: {n_bytes} bytes (model file is {MODEL_SIZE_BYTES} bytes) -> match: {n_bytes == MODEL_SIZE_BYTES}")
print(f"sha256 of embedded model: {digest}")

# %%writefile esp32_firmware/person_detection_esp32/person_detection_esp32.ino
/*
 * person_detection_esp32.ino
 * Lab 9 - Person detection (Visual Wake Words) on ESP32, fed over serial.
 *
 * STATUS: written against the TensorFlowLite_ESP32 v1.0.0 sources, but NOT yet
 *         flashed or tested on hardware.
 *
 * Library : TensorFlowLite_ESP32 (Arduino library, maintainer TANAKA Masayuki)
 *           https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32
 * Model   : tflite-micro person_detect.tflite  (INT8, input 1x96x96x1, output 1x2)
 *           converted to person_detect_model_data.h by notebook section 12.
 *           Use the ORIGINAL (unpatched) .tflite for the conversion.
 *
 * Model facts used here (from the model itself and the TFLM person_detection
 * example's model_settings.h):
 *   - input  : int8 [1,96,96,1], scale/zero-point are read from the tensor
 *   - output : int8 [1,2], scale/zero-point are read from the tensor
 *   - output index 1 = "person", index 0 = "not a person"
 *   - ops    : AveragePool2D, Conv2D, DepthwiseConv2D, Reshape, Softmax
 *
 * ------------------------------------------------------------------------
 * SERIAL PROTOCOL v1  (identical to vww_serial.py on the host)
 * ------------------------------------------------------------------------
 * Request, host -> ESP32 (binary, little-endian):
 *   [0xA5][0x5A]   sync bytes
 *   [CMD]          1 byte  : 0x01 INFER, 0x02 INFO
 *   [SEQ]          uint16  : sequence number (host never uses 0)
 *   [LEN]          uint16  : payload length (INFER: 9216, INFO: 0)
 *   [PAYLOAD]      LEN bytes: INFER = 96*96 int8 pixels, row-major, already
 *                  quantised with the model's input scale / zero-point
 *   [CRC16]        uint16  : CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF,
 *                  no reflection, no final xor) over CMD..PAYLOAD
 *
 * Response, ESP32 -> host (one ASCII line, '\n' terminated):
 *   $VWW,<seq>,<status>,<person_q>,<notperson_q>,<score_milli>,<decision>,<infer_us>*HH
 *   $INFO,<seq>,<model_bytes>,<arena_alloc>,<arena_used>,<in_scale_e8>,<in_zp>,
 *         <out_scale_e8>,<out_zp>,<person_index>,<threshold_milli>*HH
 *   HH = two hex digits, XOR of every character between '$' and '*'.
 *   Lines that do not start with '$' (for example "# ..." log lines) are
 *   informational and ignored by the host parser.
 *
 *   status: 0 OK, 1 BAD_CRC, 2 BAD_LEN, 3 RX_TIMEOUT, 4 INVOKE_FAILED,
 *           5 NOT_READY, 6 BAD_CMD
 *   score_milli = person probability * 1000 (dequantised softmax output)
 *   decision    = 1 if score_milli >= kPersonThresholdMilli, else 0
 *
 * LED: GPIO 2 ON when a person is detected, OFF otherwise (and on errors).
 * ------------------------------------------------------------------------
 * Library-specific notes
 *   - TensorFlowLite_ESP32 v1.0.0 uses the older TFLM API: the MicroInterpreter
 *     constructor takes a tflite::ErrorReporter*.
 *   - TFLITE_SCHEMA_VERSION comes from micro_interpreter.h (there is no
 *     tensorflow/lite/version.h in this library).
 *   - Newer ESP32 Arduino cores have been reported to fail compiling this
 *     library (flatbuffers "read-only member count_" error, library issue #23).
 *     If you hit it, install ESP32 core 2.0.x in the Boards Manager.
 */

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <esp_heap_caps.h>

#include "person_detect_model_data.h"   // generated by the notebook (section 12)

// ----------------------------------------------------------------------------
// Configuration - keep in sync with the host side
// ----------------------------------------------------------------------------
static const uint32_t kBaudRate           = 921600;  // host --baud must match
static const int      kLedPin             = 2;       // GPIO 2
static const int      kPersonThresholdMilli = 500;   // 0.500 person probability

// ----------------------------------------------------------------------------
// Model constants
// ----------------------------------------------------------------------------
static const int    kImageWidth    = 96;
static const int    kImageHeight   = 96;
static const int    kImageBytes    = kImageWidth * kImageHeight;  // 9216
static const int    kPersonIndex   = 1;
static const int    kNotPersonIndex = 0;
// Starting point; the real requirement is printed as "# ARENA_USED" at boot.
static const size_t kTensorArenaSize = 96 * 1024;

// ----------------------------------------------------------------------------
// Protocol constants
// ----------------------------------------------------------------------------
static const uint8_t  kSync0     = 0xA5;
static const uint8_t  kSync1     = 0x5A;
static const uint8_t  kCmdInfer  = 0x01;
static const uint8_t  kCmdInfo   = 0x02;
static const uint32_t kInterByteTimeoutMs = 1000;

enum Status : int {
  ST_OK = 0,
  ST_BAD_CRC = 1,
  ST_BAD_LEN = 2,
  ST_RX_TIMEOUT = 3,
  ST_INVOKE_FAILED = 4,
  ST_NOT_READY = 5,
  ST_BAD_CMD = 6
};

// ----------------------------------------------------------------------------
// Globals
// ----------------------------------------------------------------------------
static tflite::ErrorReporter*    gErrorReporter = nullptr;
static const tflite::Model*      gModel         = nullptr;
static tflite::MicroInterpreter* gInterpreter   = nullptr;
static TfLiteTensor*             gInput         = nullptr;
static TfLiteTensor*             gOutput        = nullptr;
static uint8_t*                  gArena         = nullptr;
static bool                      gReady         = false;
static size_t                    gArenaUsed     = 0;

static uint8_t gRxImage[kImageBytes];

// ----------------------------------------------------------------------------
// CRC-16/CCITT-FALSE (bitwise; 9 kB per frame is cheap enough)
// ----------------------------------------------------------------------------
static uint16_t crc16Update(uint16_t crc, const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

// ----------------------------------------------------------------------------
// Response helpers
// ----------------------------------------------------------------------------
static void sendLine(const char* body) {
  uint8_t cs = 0;
  for (const char* p = body; *p; ++p) cs ^= (uint8_t)*p;
  Serial.printf("$%s*%02X\n", body, cs);
}

static void sendInferResponse(uint16_t seq, int status, int personQ, int notPersonQ,
                              int scoreMilli, int decision, uint32_t inferUs) {
  char body[96];
  snprintf(body, sizeof(body), "VWW,%u,%d,%d,%d,%d,%d,%lu",
           (unsigned)seq, status, personQ, notPersonQ, scoreMilli, decision,
           (unsigned long)inferUs);
  sendLine(body);
}

static void sendError(uint16_t seq, int status) {
  digitalWrite(kLedPin, LOW);
  sendInferResponse(seq, status, 0, 0, 0, 0, 0);
}

static void sendInfo(uint16_t seq) {
  if (!gReady) {
    sendInferResponse(seq, ST_NOT_READY, 0, 0, 0, 0, 0);
    return;
  }
  char body[160];
  snprintf(body, sizeof(body), "INFO,%u,%u,%u,%u,%ld,%d,%ld,%d,%d,%d",
           (unsigned)seq,
           (unsigned)g_person_detect_model_data_len,
           (unsigned)kTensorArenaSize,
           (unsigned)gArenaUsed,
           (long)lroundf(gInput->params.scale * 1e8f),
           (int)gInput->params.zero_point,
           (long)lroundf(gOutput->params.scale * 1e8f),
           (int)gOutput->params.zero_point,
           kPersonIndex,
           kPersonThresholdMilli);
  sendLine(body);
}

// ----------------------------------------------------------------------------
// Model setup
// ----------------------------------------------------------------------------
static bool initModel() {
  static tflite::MicroErrorReporter microErrorReporter;
  gErrorReporter = &microErrorReporter;

  Serial.printf("# MODEL_BYTES=%u\n", (unsigned)g_person_detect_model_data_len);

  gModel = tflite::GetModel(g_person_detect_model_data);
  if (gModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("# ERROR model schema %u != supported %d\n",
                  (unsigned)gModel->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  gArena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (gArena == nullptr) {
    Serial.printf("# ERROR cannot allocate tensor arena of %u bytes\n",
                  (unsigned)kTensorArenaSize);
    return false;
  }

  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter staticInterpreter(
      gModel, resolver, gArena, kTensorArenaSize, gErrorReporter);
  gInterpreter = &staticInterpreter;

  if (gInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("# ERROR AllocateTensors() failed (increase kTensorArenaSize?)");
    return false;
  }

  gInput  = gInterpreter->input(0);
  gOutput = gInterpreter->output(0);
  gArenaUsed = gInterpreter->arena_used_bytes();

  // Validate against what the host protocol assumes.
  bool shapeOk =
      gInput->type == kTfLiteInt8 && gInput->dims->size == 4 &&
      gInput->dims->data[0] == 1 && gInput->dims->data[1] == kImageHeight &&
      gInput->dims->data[2] == kImageWidth && gInput->dims->data[3] == 1 &&
      (int)gInput->bytes == kImageBytes;
  bool outOk =
      gOutput->type == kTfLiteInt8 &&
      gOutput->dims->data[gOutput->dims->size - 1] == 2;
  if (!shapeOk || !outOk) {
    Serial.println("# ERROR unexpected input/output tensor type or shape");
    return false;
  }

  Serial.printf("# ARENA_ALLOC=%u\n", (unsigned)kTensorArenaSize);
  Serial.printf("# ARENA_USED=%u\n", (unsigned)gArenaUsed);
  Serial.printf("# IN_SCALE=%.8f IN_ZP=%d\n", gInput->params.scale, (int)gInput->params.zero_point);
  Serial.printf("# OUT_SCALE=%.8f OUT_ZP=%d\n", gOutput->params.scale, (int)gOutput->params.zero_point);
  Serial.printf("# THRESHOLD_MILLI=%d\n", kPersonThresholdMilli);
  return true;
}

// ----------------------------------------------------------------------------
// Serial reception
// ----------------------------------------------------------------------------
// Consumes available bytes until the 0xA5 0x5A pair is seen.
static bool waitForSync() {
  static int matched = 0;
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (matched == 0) {
      if (c == kSync0) matched = 1;
    } else {
      if (c == kSync1) {
        matched = 0;
        return true;
      }
      matched = (c == kSync0) ? 1 : 0;
    }
  }
  return false;
}

static void handleInfer(uint16_t seq, const uint8_t* hdr) {
  // Payload then CRC. Read into a scratch buffer so a bad frame never touches
  // the model input tensor.
  size_t got = Serial.readBytes(gRxImage, kImageBytes);
  uint8_t crcBytes[2];
  if (got != (size_t)kImageBytes || Serial.readBytes(crcBytes, 2) != 2) {
    sendError(seq, ST_RX_TIMEOUT);
    return;
  }
  uint16_t rxCrc = (uint16_t)crcBytes[0] | ((uint16_t)crcBytes[1] << 8);
  uint16_t crc = crc16Update(0xFFFF, hdr, 5);
  crc = crc16Update(crc, gRxImage, kImageBytes);
  if (crc != rxCrc) {
    sendError(seq, ST_BAD_CRC);
    return;
  }
  if (!gReady) {
    sendError(seq, ST_NOT_READY);
    return;
  }

  memcpy(gInput->data.int8, gRxImage, kImageBytes);

  uint32_t t0 = micros();
  TfLiteStatus invokeStatus = gInterpreter->Invoke();
  uint32_t inferUs = micros() - t0;
  if (invokeStatus != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(gErrorReporter, "Invoke failed");
    sendError(seq, ST_INVOKE_FAILED);
    return;
  }

  int8_t personQ    = gOutput->data.int8[kPersonIndex];
  int8_t notPersonQ = gOutput->data.int8[kNotPersonIndex];
  float  person     = ((int)personQ - gOutput->params.zero_point) * gOutput->params.scale;
  int    scoreMilli = (int)lroundf(person * 1000.0f);
  if (scoreMilli < 0) scoreMilli = 0;
  if (scoreMilli > 1000) scoreMilli = 1000;
  int decision = (scoreMilli >= kPersonThresholdMilli) ? 1 : 0;

  digitalWrite(kLedPin, decision ? HIGH : LOW);
  sendInferResponse(seq, ST_OK, personQ, notPersonQ, scoreMilli, decision, inferUs);
  Serial.printf("# seq=%u person=%d.%03d infer_us=%lu\n", (unsigned)seq,
                scoreMilli / 1000, scoreMilli % 1000, (unsigned long)inferUs);
}

static void handleInfo(uint16_t seq, const uint8_t* hdr) {
  uint8_t crcBytes[2];
  if (Serial.readBytes(crcBytes, 2) != 2) {
    sendError(seq, ST_RX_TIMEOUT);
    return;
  }
  uint16_t rxCrc = (uint16_t)crcBytes[0] | ((uint16_t)crcBytes[1] << 8);
  if (crc16Update(0xFFFF, hdr, 5) != rxCrc) {
    sendError(seq, ST_BAD_CRC);
    return;
  }
  sendInfo(seq);
}

// ----------------------------------------------------------------------------
// Arduino entry points
// ----------------------------------------------------------------------------
void setup() {
  pinMode(kLedPin, OUTPUT);
  digitalWrite(kLedPin, LOW);

  Serial.setRxBufferSize(16384);        // must be called before begin(); holds >1 frame
  Serial.begin(kBaudRate);
  Serial.setTimeout(kInterByteTimeoutMs);
  delay(300);

  Serial.println();
  Serial.println("# VWW lab 9 firmware, protocol v1");
  gReady = initModel();
  Serial.println(gReady ? "# READY" : "# NOT_READY");
}

void loop() {
  if (!waitForSync()) {
    delay(1);
    return;
  }

  uint8_t hdr[5];                        // CMD, SEQ(2), LEN(2)
  if (Serial.readBytes(hdr, sizeof(hdr)) != sizeof(hdr)) {
    sendError(0, ST_RX_TIMEOUT);
    return;
  }
  uint8_t  cmd = hdr[0];
  uint16_t seq = (uint16_t)hdr[1] | ((uint16_t)hdr[2] << 8);
  uint16_t len = (uint16_t)hdr[3] | ((uint16_t)hdr[4] << 8);

  if (cmd == kCmdInfer) {
    if (len != kImageBytes) {
      sendError(seq, ST_BAD_LEN);        // payload is not consumed; resync scans past it
      return;
    }
    handleInfer(seq, hdr);
  } else if (cmd == kCmdInfo) {
    if (len != 0) {
      sendError(seq, ST_BAD_LEN);
      return;
    }
    handleInfo(seq, hdr);
  } else {
    sendError(seq, ST_BAD_CMD);
  }
}

bundle_dir = OUTPUT_DIR / "hardware_bundle"
if bundle_dir.exists():
    shutil.rmtree(bundle_dir)
bundle_dir.mkdir(parents=True)
shutil.copytree("esp32_firmware", bundle_dir / "esp32_firmware")
for name in ("vww_preprocess.py", "vww_serial.py", "esp32_host_client.py"):
    shutil.copy(name, bundle_dir / name)
shutil.copy(MODEL_PATH, bundle_dir / MODEL_PATH.name)
archive = shutil.make_archive(str(OUTPUT_DIR / "lab9_hardware_bundle"), "zip", bundle_dir)
print("Created", archive)
if IN_COLAB:
    files.download(archive)

ESP32_MEASUREMENTS = {"arena_used_bytes": None, "infer_ms": None}

def record_esp32_measurements(arena_used_bytes=None, infer_ms=None):
    """Enter values read from the ESP32 (e.g. '# ARENA_USED=...' line, '$VWW' infer_us / 1000)."""
    if arena_used_bytes is not None:
        ESP32_MEASUREMENTS["arena_used_bytes"] = int(arena_used_bytes)
    if infer_ms is not None:
        ESP32_MEASUREMENTS["infer_ms"] = float(infer_ms)

def build_results_table():
    host = np.array(HOST_INFERENCE_MS)
    host_txt = (f"{host.mean():.2f} ms mean (median {np.median(host):.2f}, SD {host.std():.2f}, n={len(host)}) "
                f"- measured on the notebook host (Colab VM CPU)" if len(host) else "Not yet measured")
    m = compute_metrics(scene_df)
    acc_txt = (f"{m['accuracy'] * 100:.0f} % ({m['correct']}/{m['evaluated']} scenes, host-side)"
               if m else "Calculated from actual observations (none recorded yet)")
    arena = ESP32_MEASUREMENTS["arena_used_bytes"]
    esp_ms = ESP32_MEASUREMENTS["infer_ms"]
    return pd.DataFrame({"Parameter": ["Model size", "Tensor arena usage", "ESP32 inference time",
                                       "Laptop inference time", "Detection accuracy"],
                         "Measurement": [f"{MODEL_SIZE_KB:.2f} KB ({MODEL_SIZE_BYTES} bytes), measured from the model file",
                                         "To be measured on ESP32" if arena is None else f"{arena} bytes ({arena / 1024:.1f} KB), reported by ESP32",
                                         "To be measured on ESP32" if esp_ms is None else f"{esp_ms:.2f} ms, reported by ESP32",
                                         host_txt, acc_txt]})

pd.set_option("display.max_colwidth", None)
display(build_results_table())

def list_failures():
    done = scene_df[scene_df["Correct"].notna()]
    bad = done[done["Correct"] == False]       # noqa: E712 (object column of True/False)
    if bad.empty:
        print("No incorrect predictions recorded (or nothing recorded yet).")
    else:
        display(bad[["Scene", "Description", "Ground Truth", "Predicted", "Person Score", "Observations"]])
    return list(bad["Scene"])

def threshold_sweep(thresholds=np.round(np.arange(0.1, 0.95, 0.1), 2)):
    """Accuracy of the recorded scene scores at different thresholds (uses stored scores only)."""
    done = scene_df[scene_df["Person Score"].notna()]
    if done.empty:
        print("No recorded scenes yet."); return None
    rows = []
    for t in thresholds:
        pred = np.where(done["Person Score"] >= t, "Person", "No Person")
        rows.append({"threshold": t, "correct": int((pred == done["Ground Truth"].values).sum()), "of": len(done)})
    out = pd.DataFrame(rows)
    display(out)
    return out

def compare_preprocessing(scene_number):
    """Re-run a saved scene image with each aspect mode (squash vs center_crop)."""
    path = scene_df.at[_row(scene_number), "Image File"]
    if not path:
        print("Scene not recorded yet."); return
    img = cv2.imread(path)
    rows = []
    for mode in ("squash", "center_crop"):
        r = run_laptop_inference(img, aspect_mode=mode, record_time=False)
        rows.append({"aspect_mode": mode, "person_score": round(r["score"], 4), "label": r["label"]})
    display(pd.DataFrame(rows))

failing_scenes = list_failures()

CAUSES = ["Low lighting", "Partial visibility", "Small / distant person",
          "Incorrect preprocessing", "Quantization mismatch", "Threshold selection", "Other"]

failure_template = pd.DataFrame({
    "Failure case":            ["1", "2"],
    "Scene number":            ["", ""],
    "Ground truth":            ["", ""],
    "Predicted / score":       ["", ""],
    "Suspected cause":         ["TO BE COMPLETED (choose from CAUSES)", "TO BE COMPLETED (choose from CAUSES)"],
    "Evidence (image, score, what you saw)": ["TO BE COMPLETED", "TO BE COMPLETED"],
    "Test to confirm the cause":             ["TO BE COMPLETED", "TO BE COMPLETED"],
    "Result of that test":                   ["TO BE COMPLETED", "TO BE COMPLETED"],
    "Possible improvement":                  ["TO BE COMPLETED", "TO BE COMPLETED"],
})
display(failure_template)
print("Candidate causes:", CAUSES)
