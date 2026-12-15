import tensorflow as tf
import numpy as np
import os, zipfile, urllib.request, random

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

IMG_SIZE      = 96          # required by the lab
PER_CLASS     = 800         # 800 person + 800 no-person
ALPHA         = 0.35        # MobileNetV2 width multiplier
HEAD_EPOCHS   = 15          # stage 1: train the new head only
FINETUNE_EPOCHS = 15        # stage 2: unfreeze the top of the base
UNFREEZE_LAYERS = 30        # how many top base layers to unfreeze

FLASH_BUDGET_KB = 1024      # 1 MB
RAM_BUDGET_KB   = 256       # 256 KB

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU') or "NONE - switch to a GPU runtime!")

os.makedirs('coco', exist_ok=True)

def fetch(url, out):
    if os.path.exists(out):
        print("already have", out); return
    print("downloading", url)
    urllib.request.urlretrieve(url, out)
    with zipfile.ZipFile(out) as z:
        z.extractall('coco')
    print("ready")

fetch('http://images.cocodataset.org/zips/val2017.zip', 'coco/val2017.zip')
fetch('http://images.cocodataset.org/annotations/annotations_trainval2017.zip',
      'coco/annotations.zip')

print("\nimages on disk:", len(os.listdir('coco/val2017')))

from pycocotools.coco import COCO

coco = COCO('coco/annotations/instances_val2017.json')
person_id = coco.getCatIds(catNms=['person'])[0]
AREA_RULE = 0.005        # 0.5 %

records, dropped = [], 0

for img_id in sorted(coco.getImgIds()):
    info = coco.loadImgs(img_id)[0]
    img_area = info['width'] * info['height']
    anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, catIds=[person_id], iscrowd=None))

    if len(anns) == 0:
        label = 0                                           # no person at all
    elif any(a['area'] > AREA_RULE * img_area for a in anns):
        label = 1                                           # person big enough
    else:
        dropped += 1; continue                              # only tiny people

    records.append(('coco/val2017/' + info['file_name'], label))

n_person = sum(l for _, l in records)
n_none   = len(records) - n_person

print("=== TASK 1: CLASS COUNTS ===")
print(f"person    (1) : {n_person:5d}  ({100*n_person/len(records):.1f}%)")
print(f"no-person (0) : {n_none:5d}  ({100*n_none/len(records):.1f}%)")
print(f"total usable  : {len(records):5d}")
print(f"dropped       : {dropped:5d}  (person present but every box < 0.5%)")

import matplotlib.pyplot as plt
from PIL import Image

persons = [p for p, l in records if l == 1][:6]
nones   = [p for p, l in records if l == 0][:6]

fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
for ax, path in zip(axes[0], persons):
    ax.imshow(Image.open(path).convert('RGB')); ax.axis('off')
for ax, path in zip(axes[1], nones):
    ax.imshow(Image.open(path).convert('RGB')); ax.axis('off')
axes[0][0].set_ylabel('PERSON'); axes[1][0].set_ylabel('NO PERSON')
fig.text(0.5, 0.95, 'PERSON  (label 1)', ha='center', fontsize=13, color='green')
fig.text(0.5, 0.47, 'NO PERSON  (label 0)', ha='center', fontsize=13, color='gray')
plt.tight_layout(rect=[0, 0, 1, 0.93]); plt.show()

random.shuffle(records)

ones  = [r for r in records if r[1] == 1][:PER_CLASS]
zeros = [r for r in records if r[1] == 0][:PER_CLASS]
balanced = ones + zeros
random.shuffle(balanced)

print(f"balanced dataset: {len(balanced)} images "
      f"({len(ones)} person + {len(zeros)} no-person)")
print("baseline to beat : 50.0%  (coin flip)")

from tqdm import tqdm

def load_images(items, size):
    X = np.zeros((len(items), size, size, 3), dtype=np.uint8)
    y = np.zeros(len(items), dtype=np.float32)
    for i, (path, label) in enumerate(tqdm(items, desc=f"resizing to {size}x{size}")):
        img = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
        X[i], y[i] = np.asarray(img), label
    return X, y

X, y = load_images(balanced, IMG_SIZE)
print("\nX:", X.shape, X.dtype, f"({X.nbytes/1e6:.0f} MB)")

from sklearn.model_selection import train_test_split

# 70 : 15 : 15, stratified so every split stays 50/50
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

print("=== TASK 2: SPLIT ===")
for name, yy in [("train", y_tr), ("validation", y_val), ("test", y_te)]:
    print(f"{name:11s}: {len(yy):4d} images   "
          f"person {int(yy.sum()):3d} / no-person {int(len(yy)-yy.sum()):3d}   "
          f"({100*len(yy)/len(y):.0f}%)")
print(f"\nimage shape: {X_tr.shape[1:]}")

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomBrightness(0.25, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.20),
], name='augment')

BATCH = 32
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
            .shuffle(len(X_tr), seed=SEED)
            .batch(BATCH)
            .map(lambda a, b: (augment(a, training=True), b), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))
val_ds   = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH).prefetch(AUTOTUNE)
test_ds  = tf.data.Dataset.from_tensor_slices((X_te,  y_te )).batch(BATCH).prefetch(AUTOTUNE)

print("datasets ready - augmentation applies to TRAIN only")

base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    alpha=ALPHA,
    include_top=False,
    weights='imagenet')

base.trainable = False          # <-- FREEZE

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    tf.keras.layers.Rescaling(1./127.5, offset=-1),   # uint8 -> [-1, 1]
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation='sigmoid'),   # probability of "person"
], name='vww_transfer')

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='binary_crossentropy',
              metrics=['accuracy'])

def param_report(m, title):
    tr = sum(tf.keras.backend.count_params(w) for w in m.trainable_weights)
    fz = sum(tf.keras.backend.count_params(w) for w in m.non_trainable_weights)
    print(f"=== {title} ===")
    print(f"trainable : {tr:>9,}  ({100*tr/(tr+fz):5.2f}%)")
    print(f"frozen    : {fz:>9,}  ({100*fz/(tr+fz):5.2f}%)")
    print(f"total     : {tr+fz:>9,}")
    return tr, fz

tr_stage1, fz_stage1 = param_report(model, "TASK 3: STAGE 1 (base frozen)")

es1 = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5,
                                      restore_best_weights=True)

hist1 = model.fit(train_ds, validation_data=val_ds,
                  epochs=HEAD_EPOCHS, callbacks=[es1], verbose=1)

acc_stage1 = max(hist1.history['val_accuracy'])
print(f"\nStage 1 best validation accuracy: {acc_stage1:.2%}")

base.trainable = True

# freeze everything except the top UNFREEZE_LAYERS layers
for layer in base.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

# BatchNorm layers must STAY frozen - their running statistics would be
# corrupted by our tiny batches
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),   # <-- 100x lower
              loss='binary_crossentropy',
              metrics=['accuracy'])

print(f"base has {len(base.layers)} layers, unfroze the top {UNFREEZE_LAYERS}\n")
tr_stage2, fz_stage2 = param_report(model, "TASK 4: STAGE 2 (fine-tuning)")

es2 = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=6,
                                      restore_best_weights=True)

hist2 = model.fit(train_ds, validation_data=val_ds,
                  epochs=FINETUNE_EPOCHS, callbacks=[es2], verbose=1)

acc_stage2 = max(hist2.history['val_accuracy'])
print(f"\nStage 1 (frozen)      : {acc_stage1:.2%}")
print(f"Stage 2 (fine-tuned)  : {acc_stage2:.2%}")
print(f"gain from fine-tuning : {(acc_stage2-acc_stage1)*100:+.2f} points")

# Combined learning curves across both stages
acc     = hist1.history['accuracy']      + hist2.history['accuracy']
val_acc = hist1.history['val_accuracy']  + hist2.history['val_accuracy']
loss    = hist1.history['loss']          + hist2.history['loss']
val_loss= hist1.history['val_loss']      + hist2.history['val_loss']
switch  = len(hist1.history['accuracy'])

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(acc, label='train'); ax[0].plot(val_acc, label='validation')
ax[0].axvline(switch-0.5, ls='--', c='purple', label='fine-tuning starts')
ax[0].axhline(0.5, ls=':', c='r', label='coin flip')
ax[0].set_title('Accuracy'); ax[0].set_xlabel('epoch'); ax[0].legend(); ax[0].grid(alpha=.3)

ax[1].plot(loss, label='train'); ax[1].plot(val_loss, label='validation')
ax[1].axvline(switch-0.5, ls='--', c='purple')
ax[1].set_title('Loss'); ax[1].set_xlabel('epoch'); ax[1].legend(); ax[1].grid(alpha=.3)
plt.suptitle('Task 4: transfer learning then fine-tuning')
plt.tight_layout(); plt.show()

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

probs_float = model.predict(X_te, verbose=0).flatten()
pred_float  = (probs_float >= 0.5).astype(int)
y_true      = y_te.astype(int)

acc  = accuracy_score(y_true, pred_float)
prec = precision_score(y_true, pred_float, zero_division=0)
rec  = recall_score(y_true, pred_float, zero_division=0)
f1   = f1_score(y_true, pred_float, zero_division=0)

print("=== TASK 5: TEST SET (float model, threshold 0.5) ===")
print(f"accuracy  : {acc:.2%}")
print(f"precision : {prec:.2%}   (of those we called 'person', how many were)")
print(f"recall    : {rec:.2%}   (of all real people, how many we caught)")
print(f"f1-score  : {f1:.2%}\n")
print(classification_report(y_true, pred_float,
                            target_names=['no-person', 'person'], digits=3))

cm = confusion_matrix(y_true, pred_float)
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.imshow(cm, cmap='Blues')
labels = [['TN\n', 'FP\n'], ['FN\n', 'TP\n']]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{labels[i][j]}{cm[i,j]}", ha='center', va='center', fontsize=14)
ax.set_xticks([0,1], ['no-person','person']); ax.set_yticks([0,1], ['no-person','person'])
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title('Test set confusion matrix')
plt.tight_layout(); plt.show()

print(f"False negatives (lights switch off on a reader): {fn}")
print(f"False positives (lights stay on in empty bay)  : {fp}")
print("\n-> " + ("FN dominate: the model misses people. Lower the threshold."
                 if fn > fp else
                 "FP dominate: the model over-triggers. Wastes power but is SAFE for users."))

wrong = np.where(pred_float != y_true)[0]
print(f"{len(wrong)} misclassified out of {len(y_true)}")

order = wrong[np.argsort(-np.abs(probs_float[wrong] - 0.5))]   # most confident errors first
show  = order[:12]

fig, axes = plt.subplots(2, 6, figsize=(15, 5.6))
for ax, idx in zip(axes.flat, show):
    ax.imshow(X_te[idx]); ax.axis('off')
    true_lbl = 'person' if y_true[idx] else 'no-person'
    ax.set_title(f"true: {true_lbl}\npredicted: {probs_float[idx]:.2f}",
                 fontsize=9, color='red')
for ax in axes.flat[len(show):]:
    ax.axis('off')
plt.suptitle('Most confident mistakes', fontsize=13)
plt.tight_layout(); plt.show()

def representative_data_gen():
    for i in range(min(200, len(X_tr))):
        yield [X_tr[i:i+1].astype(np.float32)]

# float32 baseline
float_tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()

# full int8
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative_data_gen
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type  = tf.uint8      # raw camera pixels go straight in
conv.inference_output_type = tf.uint8
int8_tflite = conv.convert()

open('vww_float32.tflite','wb').write(float_tflite)
open('vww_int8.tflite','wb').write(int8_tflite)

size_float = len(float_tflite)/1024
size_int8  = len(int8_tflite)/1024

print("=== TASK 6: SIZE ===")
print(f"float32 : {size_float:7.1f} KB")
print(f"int8    : {size_int8:7.1f} KB   ({size_float/size_int8:.1f}x smaller)")
print(f"\n1 MB FLASH BUDGET: {'PASS' if size_int8 < FLASH_BUDGET_KB else 'FAIL'}"
      f"  ({size_int8:.0f} / {FLASH_BUDGET_KB} KB)")

# Does it still fit in 256 KB of RAM? Estimate the largest activation buffer.
peak = 0
for layer in base.layers:
    try:
        shp = layer.output.shape
    except Exception:
        continue
    if len(shp) == 4:
        peak = max(peak, int(shp[1]) * int(shp[2]) * int(shp[3]))

peak_kb = (peak + IMG_SIZE*IMG_SIZE*3) / 1024
print(f"peak activation (int8, estimated): {peak_kb:.1f} KB")
print(f"256 KB RAM BUDGET: {'PASS' if peak_kb < RAM_BUDGET_KB else 'FAIL'}"
      f"  ({peak_kb:.0f} / {RAM_BUDGET_KB} KB)")

interp = tf.lite.Interpreter(model_content=int8_tflite)
interp.allocate_tensors()
inp_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
out_scale, out_zp = out_d['quantization']

print("input :", inp_d['shape'], inp_d['dtype'].__name__)
print("output:", out_d['shape'], out_d['dtype'].__name__,
      f"| scale={out_scale:.6f} zero_point={out_zp}\n")

def int8_probability(img_uint8):
    """img_uint8: (H, W, 3) uint8 -> probability of 'person' as a float."""
    interp.set_tensor(inp_d['index'], img_uint8[None].astype(inp_d['dtype']))
    interp.invoke()
    raw = interp.get_tensor(out_d['index'])[0][0]
    return float((int(raw) - out_zp) * out_scale)

probs_int8 = np.array([int8_probability(X_te[i]) for i in tqdm(range(len(X_te)),
                                                               desc="int8 inference")])
pred_int8  = (probs_int8 >= 0.5).astype(int)

acc_i8  = accuracy_score(y_true, pred_int8)
prec_i8 = precision_score(y_true, pred_int8, zero_division=0)
rec_i8  = recall_score(y_true, pred_int8, zero_division=0)

print("\n=== TASK 6: FLOAT vs INT8 ===")
print(f"{'':12s}{'float32':>10s}{'int8':>10s}{'change':>10s}")
print(f"{'size (KB)':12s}{size_float:10.1f}{size_int8:10.1f}{size_int8-size_float:+10.1f}")
print(f"{'accuracy':12s}{acc:10.2%}{acc_i8:10.2%}{(acc_i8-acc)*100:+9.2f}p")
print(f"{'precision':12s}{prec:10.2%}{prec_i8:10.2%}{(prec_i8-prec)*100:+9.2f}p")
print(f"{'recall':12s}{rec:10.2%}{rec_i8:10.2%}{(rec_i8-rec)*100:+9.2f}p")

thresholds = np.arange(0.05, 0.96, 0.05)
rows = []
for t in thresholds:
    p = (probs_int8 >= t).astype(int)
    rows.append((t, accuracy_score(y_true, p),
                 precision_score(y_true, p, zero_division=0),
                 recall_score(y_true, p, zero_division=0),
                 int(((p == 0) & (y_true == 1)).sum()),    # false negatives
                 int(((p == 1) & (y_true == 0)).sum())))   # false positives

import pandas as pd
tbl = pd.DataFrame(rows, columns=['threshold','accuracy','precision','recall','FN','FP'])

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].plot(tbl.threshold, tbl.accuracy,  'o-', label='accuracy')
ax[0].plot(tbl.threshold, tbl.precision, 's-', label='precision')
ax[0].plot(tbl.threshold, tbl.recall,    '^-', label='recall')
ax[0].axvline(0.5, ls=':', c='gray'); ax[0].set_xlabel('threshold')
ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_title('Metrics vs threshold')

ax[1].plot(tbl.threshold, tbl.FN, 'o-', c='crimson', label='FN (lights off on a reader)')
ax[1].plot(tbl.threshold, tbl.FP, 's-', c='steelblue', label='FP (lights on, bay empty)')
ax[1].set_xlabel('threshold'); ax[1].legend(); ax[1].grid(alpha=.3)
ax[1].set_title('The two mistakes')
plt.tight_layout(); plt.show()

print(tbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# Pick the lowest threshold that still keeps recall high - safest for the library
TARGET_RECALL = 0.95
ok = tbl[tbl.recall >= TARGET_RECALL]

if len(ok):
    best = ok.sort_values('accuracy', ascending=False).iloc[0]
    RECOMMENDED = float(best.threshold)
else:
    best = tbl.sort_values('recall', ascending=False).iloc[0]
    RECOMMENDED = float(best.threshold)
    print(f"(no threshold reached {TARGET_RECALL:.0%} recall - using the highest available)")

print(f"=== TASK 7: RECOMMENDED THRESHOLD = {RECOMMENDED:.2f} ===")
print(f"  accuracy  {best.accuracy:.2%}")
print(f"  precision {best.precision:.2%}")
print(f"  recall    {best.recall:.2%}")
print(f"  FN {int(best.FN)}  (readers left in the dark)")
print(f"  FP {int(best.FP)}  (lights left on unnecessarily)")
print("\nJustification: in a library, leaving a light on wastes a few watts,")
print("but switching it off on someone reading is a real failure. We accept")
print("more false positives to drive false negatives near zero.")

from google.colab import files

print("Upload your 5 phone photos...")
uploaded = files.upload()

phone_files = list(uploaded.keys())
print(f"\n{len(phone_files)} image(s) uploaded")

fig, axes = plt.subplots(1, max(len(phone_files), 2), figsize=(3.1*max(len(phone_files),2), 4.2))
axes = np.atleast_1d(axes)

print(f"{'file':28s}{'prob':>8s}{'@0.50':>10s}{f'@{RECOMMENDED:.2f}':>10s}")
print("-" * 56)

for ax, fname in zip(axes, phone_files):
    img  = Image.open(fname).convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr  = np.asarray(img, dtype=np.uint8)
    prob = int8_probability(arr)

    at50  = 'PERSON' if prob >= 0.50        else 'empty'
    atrec = 'PERSON' if prob >= RECOMMENDED else 'empty'
    print(f"{fname[:27]:28s}{prob:8.3f}{at50:>10s}{atrec:>10s}")

    ax.imshow(img); ax.axis('off')
    ax.set_title(f"{prob:.2f}\n{atrec}", fontsize=11,
                 color=('green' if atrec == 'PERSON' else 'gray'))

for ax in axes[len(phone_files):]:
    ax.axis('off')
plt.suptitle(f'Live phone test  (threshold {RECOMMENDED:.2f})', fontsize=13)
plt.tight_layout(); plt.show()

print("QUANTIZATION CONSTANTS CHOSEN BY THE CONVERTER")
in_scale, in_zp = inp_d['quantization']
print(f"  input : scale={in_scale:.8f}  zero_point={in_zp}  dtype={inp_d['dtype'].__name__}")
print(f"  output: scale={out_scale:.8f}  zero_point={out_zp}  dtype={out_d['dtype'].__name__}")
print(f"\n  so: probability = (raw - {out_zp}) * {out_scale:.8f}")
if abs(out_scale - 1/256) < 1e-6 and out_zp == 0:
    print(f"      which is simply  probability = raw / 256\n")

print("TRACING EACH PHOTO FROM PIXELS TO PROBABILITY")
print(f"{'file':24s}{'pixels in':>14s}{'raw uint8':>11s}{'arithmetic':>22s}{'prob':>8s}")
print("-" * 79)

for fname in phone_files:
    img = Image.open(fname).convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)

    # step 3-7: run it and read the RAW integer, before any dequantization
    interp.set_tensor(inp_d['index'], arr[None].astype(inp_d['dtype']))
    interp.invoke()
    raw = int(interp.get_tensor(out_d['index'])[0][0])

    # step 8: the arithmetic, done by hand
    prob_manual = (raw - out_zp) * out_scale
    prob_fn     = int8_probability(arr)          # the helper used earlier
    assert abs(prob_manual - prob_fn) < 1e-9, "hand arithmetic disagrees with the helper!"

    print(f"{fname[:23]:24s}{str(arr.shape):>14s}{raw:>11d}"
          f"{f'({raw} - {out_zp}) x {out_scale:.5f}':>22s}{prob_manual:>8.3f}")

print("\nEvery printed probability is just that integer divided by 256.")

probs_phone, names = [], []
for fname in phone_files:
    img = Image.open(fname).convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    probs_phone.append(int8_probability(np.asarray(img, dtype=np.uint8)))
    names.append(fname)
probs_phone = np.array(probs_phone)

# Tell the script which photos actually contain a person.
# Edit this list if your filenames differ.
truth = np.array([1 if 'person' in n.lower() else 0 for n in names])

pos, neg = probs_phone[truth == 1], probs_phone[truth == 0]
print("person scenes :", np.round(sorted(pos), 3))
print("empty  scenes :", np.round(sorted(neg), 3))

if len(pos) and len(neg) and neg.max() < pos.min():
    lo, hi = neg.max(), pos.min()
    safe = round(float(np.sqrt(max(lo, 1e-6) * hi)), 2)      # geometric middle of the gap
    print(f"\nclean gap between {lo:.3f} and {hi:.3f}")
    print(f"a threshold anywhere inside that gap scores 5/5")
    print(f"\nsuggested operating point: {safe:.2f}")
    print(f"  {safe/max(lo,1e-6):.1f}x above the worst empty scene")
    print(f"  {hi/safe:.1f}x below the weakest person detection")
    print(f"\ncompare: the sweep on COCO test data recommended {RECOMMENDED:.2f}")
else:
    print("\nNo clean gap - the clusters overlap. Report this honestly:")
    print("no single threshold separates your five photos, so more data is needed.")

for n, p, t in zip(names, probs_phone, truth):
    at50 = 'PERSON' if p >= 0.5 else 'empty'
    ok50 = 'OK' if (p >= 0.5) == (t == 1) else 'WRONG'
    print(f"  {n[:26]:27s} {p:.3f}   @0.50 -> {at50:6s} {ok50}")

data = open('vww_int8.tflite','rb').read()

with open('vww_lab7_model.h','w') as f:
    f.write("// Lab 7 - Visual Wake Words, MobileNetV2 alpha=0.35\n")
    f.write(f"// {IMG_SIZE}x{IMG_SIZE}, int8, test accuracy {acc_i8:.2%}, "
            f"threshold {RECOMMENDED:.2f}\n\n")
    f.write("alignas(8) const unsigned char vww_model[] = {\n")
    f.write(',\n'.join('  ' + ', '.join(f'0x{b:02x}' for b in data[i:i+12])
                        for i in range(0, len(data), 12)))
    f.write(f"\n}};\nconst unsigned int vww_model_len = {len(data)};\n")

print("bytes written:", len(data))
assert len(data) > 0, "export failed - header is empty!"
print("header OK")

import pandas as pd
from google.colab import files

summary = pd.DataFrame([{
    'Images (per class)' : PER_CLASS,
    'Train/Val/Test'     : f"{len(y_tr)}/{len(y_val)}/{len(y_te)}",
    'Trainable (stage 1)': f"{tr_stage1:,}",
    'Trainable (stage 2)': f"{tr_stage2:,}",
    'Val acc (frozen)'   : f"{acc_stage1:.2%}",
    'Val acc (fine-tuned)': f"{acc_stage2:.2%}",
    'Test accuracy'      : f"{acc:.2%}",
    'Test precision'     : f"{prec:.2%}",
    'Test recall'        : f"{rec:.2%}",
    'float32 size (KB)'  : f"{size_float:.0f}",
    'int8 size (KB)'     : f"{size_int8:.0f}",
    'int8 accuracy'      : f"{acc_i8:.2%}",
    'Fits 1 MB flash'    : 'Y' if size_int8 < FLASH_BUDGET_KB else 'N',
    'Fits 256 KB RAM'    : 'Y' if peak_kb < RAM_BUDGET_KB else 'N',
    'Threshold'          : f"{RECOMMENDED:.2f}",
}]).T
summary.columns = ['value']
print(summary.to_string())
summary.to_csv('lab7_results.csv')

files.download('vww_int8.tflite')
files.download('vww_lab7_model.h')
files.download('lab7_results.csv')
