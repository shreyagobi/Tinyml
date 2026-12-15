
import os, glob, json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED); tf.keras.utils.set_random_seed(SEED)
SPELLS = ['idle', 'protego', 'expelliarmus', 'leviosa']
print('TensorFlow', tf.__version__)


try:
    from google.colab import files
    files.upload()
except Exception:
    pass

import zipfile
from scipy.signal import butter, filtfilt
DIRS = ['.', 'data', '/content', '/content/data', '/mnt/user-data/uploads']

def find(word):
    for d in DIRS:
        hits = sorted(glob.glob(os.path.join(d, f'*{word}*.csv')))
        hits = [h for h in hits if 'spell_features' not in h]
        if hits: return hits[0]
    return None

FILES = {s: find(s) for s in SPELLS + ['duel', 'partner']}
ZIPS = [z for d in DIRS for z in sorted(glob.glob(os.path.join(d, '*.zip')))
        if 'Accelerometer.csv' in ' '.join(zipfile.ZipFile(z).namelist())]
FILES['duel_zip'] = ZIPS[0] if ZIPS else None
for k, v in FILES.items(): print(f'{k:13s} -> {v}')

def load_phyphox(path):
    # Phyphox CSV: tab separated, columns = time, x, y, z, |a|
    df = pd.read_csv(path, sep=None, engine='python')
    df.columns = ['t', 'x', 'y', 'z', 'a']
    return df

def read_zip_sensor(path, name):
    z = zipfile.ZipFile(path)
    n = [m for m in z.namelist() if m.endswith(name)][0]
    d = pd.read_csv(z.open(n)); d.columns = ['t', 'x', 'y', 'z']
    return d

def load_phyphox_zip(path, fs_target):
    # 'Acceleration with g' -> remove gravity (slow part) -> resample to the training rate
    acc = read_zip_sensor(path, 'Accelerometer.csv')
    fs = 1 / np.median(np.diff(acc.t))
    b, a = butter(2, 0.3 / (fs / 2))                     # gravity = everything slower than 0.3 Hz
    xyz = acc[['x', 'y', 'z']].values
    lin = xyz - filtfilt(b, a, xyz, axis=0)
    t_new = np.arange(acc.t.iloc[0], acc.t.iloc[-1], 1 / fs_target)
    out = pd.DataFrame({'t': t_new})
    for i, c in enumerate('xyz'): out[c] = np.interp(t_new, acc.t.values, lin[:, i])
    out['a'] = np.linalg.norm(out[['x', 'y', 'z']].values, axis=1)
    return out

raw = {s: load_phyphox(FILES[s]) for s in SPELLS}
duel = load_phyphox(FILES['duel'])

rows = []
for s, df in list(raw.items()) + [('duel', duel)]:
    fs = 1 / np.median(np.diff(df.t))
    rows.append([s, len(df), round(df.t.iloc[-1], 1), round(fs), round(df.a.mean(), 2), round(df.a.std(), 2)])
summary = pd.DataFrame(rows, columns=['recording', 'samples', 'duration_s', 'sampling_Hz', 'mean_|a|', 'std_|a|'])
FS = int(summary.sampling_Hz.median())
summary

# EVIDENCE for the sensor: is the spell signal much bigger than the "noise" of a still hand?
idle_noise = raw['idle'].a.std()
ev = []
for s in SPELLS:
    a = raw[s].a
    ev.append([s, round(a.mean(), 2), round(a.std(), 2), round(a.std() / idle_noise, 1)])
ev = pd.DataFrame(ev, columns=['spell', 'mean_|a|', 'std_|a|', 'signal / idle-noise ratio'])
display(ev) if 'display' in dir() else print(ev)

fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for ax, s in zip(axes, SPELLS):
    d = raw[s][(raw[s].t > 5) & (raw[s].t < 11)]
    for c in 'xyz': ax.plot(d.t, d[c], lw=0.8, label=c)
    ax.set_ylabel(s); ax.grid(alpha=.3)
axes[0].legend(ncol=3); axes[-1].set_xlabel('time (s)')
fig.suptitle('6 seconds of each spell, raw linear acceleration x / y / z (m/s²)')
plt.tight_layout(); plt.show()

# Extra evidence from the iPhone duel (Duel.zip): it recorded the accelerometer AND the gyroscope together
if FILES['duel_zip']:
    acc_z = read_zip_sensor(FILES['duel_zip'], 'Accelerometer.csv')
    gyr_z = read_zip_sensor(FILES['duel_zip'], 'Gyroscope.csv')
    rows = []
    for name, d, unit in [('Accelerometer (with g)', acc_z, 'm/s²'), ('Gyroscope', gyr_z, 'rad/s')]:
        m = np.linalg.norm(d[['x', 'y', 'z']].values, axis=1)
        still, move = m[(d.t > 0.5) & (d.t < 5.5)], m[(d.t > 8) & (d.t < 36)]
        rows.append([name, unit, round(still.std(), 3), round(move.std(), 3), round(move.std() / still.std(), 1),
                     round(still.mean(), 2)])
    sens = pd.DataFrame(rows, columns=['sensor', 'unit', 'std when still (0.5-5.5 s)', 'std while casting (8-36 s)',
                                       'signal / still ratio', 'mean when still'])
    print(sens.to_string(index=False))
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
    ax[0].plot(acc_z.t, np.linalg.norm(acc_z[['x','y','z']].values, axis=1), lw=.6); ax[0].set_ylabel('|acc| m/s²')
    ax[1].plot(gyr_z.t, np.linalg.norm(gyr_z[['x','y','z']].values, axis=1), lw=.6, c='C1'); ax[1].set_ylabel('|gyro| rad/s')
    ax[1].set_xlabel('time (s)'); fig.suptitle('Same duel, two sensors (iPhone)'); plt.tight_layout(); plt.show()

# How much data is enough? (numbers for Hermione)
WIN_S, STEP_S, TRIM_S = 1.5, 0.5, 2.0
win, step = int(WIN_S * FS), int(STEP_S * FS)
print(f'Sampling rate      : {FS} Hz  -> one sample every {1000/FS:.1f} ms')
print(f'One spell lasts    : ~{WIN_S} s -> {win} samples per window')
for s in SPELLS:
    usable = raw[s].t.iloc[-1] - 2 * TRIM_S
    print(f'{s:13s}: usable {usable:4.1f} s -> ~{int(usable/WIN_S)} separate casts, '
          f'{int((usable-WIN_S)/STEP_S)+1} windows with {STEP_S}s step')

def window_features(w):
    # w: (samples, 4) array of x, y, z, |a|  ->  23 numbers
    f = []
    for i in range(4):              # x, y, z, |a|
        c = w[:, i]
        f += [c.mean(), c.std(), c.min(), c.max(), np.sqrt(np.mean(c**2))]
    for i in range(3):              # zero crossings of x, y, z = how often the direction flips
        c = w[:, i] - w[:, i].mean()
        f.append(np.sum(np.diff(np.sign(c)) != 0) / len(c))
    return f

FEAT_NAMES = [f'{ax}_{st}' for ax in ['x', 'y', 'z', 'mag'] for st in ['mean', 'std', 'min', 'max', 'rms']] \
             + ['x_zcr', 'y_zcr', 'z_zcr']

def make_windows(df, win=win, step=step, trim=TRIM_S):
    d = df[(df.t > df.t.iloc[0] + trim) & (df.t < df.t.iloc[-1] - trim)]
    arr, t = d[['x', 'y', 'z', 'a']].values, d.t.values
    X, T = [], []
    for s0 in range(0, len(arr) - win + 1, step):
        X.append(window_features(arr[s0:s0 + win])); T.append(t[s0 + win // 2])
    return np.array(X), np.array(T)

rows = []
for label, s in enumerate(SPELLS):
    X, T = make_windows(raw[s])
    for x, tc in zip(X, T): rows.append(list(x) + [tc, s, label])
feat = pd.DataFrame(rows, columns=FEAT_NAMES + ['t_center', 'spell', 'label'])
feat.to_csv('spell_features.csv', index=False)
print(feat.spell.value_counts().to_string()); print('saved spell_features.csv', feat.shape)

# ONE plot for Hermione: how hard + how jerky each window is
plt.figure(figsize=(7, 5))
for s in SPELLS:
    d = feat[feat.spell == s]
    plt.scatter(d.mag_mean, d.mag_std, label=s, alpha=.7, s=25)
plt.xscale('log'); plt.yscale('log')
plt.xlabel('average acceleration in window, mean |a| (m/s², log)')
plt.ylabel('variation inside window, std |a| (m/s², log)')
plt.title('Each dot = one 1.5 s window'); plt.legend(); plt.grid(alpha=.3, which='both'); plt.show()
print(feat.groupby('spell')[['mag_mean', 'mag_std', 'x_zcr', 'z_zcr']].median().round(3))

# Train / test split by TIME (first 75 % of each recording -> train, last 25 % -> test).
# A random split would leak: overlapping windows share 2/3 of their samples.
train_idx, test_idx = [], []
for s in SPELLS:
    idx = feat.index[feat.spell == s].values
    cut = int(len(idx) * 0.75)
    train_idx += list(idx[:cut]); test_idx += list(idx[cut:])
X_all = feat[FEAT_NAMES].values.astype(np.float32); y_all = feat.label.values
X_train_raw, y_train = X_all[train_idx], y_all[train_idx]
X_test_raw,  y_test  = X_all[test_idx],  y_all[test_idx]

# Standardise using TRAIN statistics only; save them, the wand needs them too
mu, sd = X_train_raw.mean(0), X_train_raw.std(0) + 1e-6
norm = lambda X: ((X - mu) / sd).astype(np.float32)
X_train, X_test = norm(X_train_raw), norm(X_test_raw)
json.dump({'window_s': WIN_S, 'step_s': STEP_S, 'fs_hz': FS, 'features': FEAT_NAMES,
           'mean': mu.tolist(), 'std': sd.tolist(), 'labels': SPELLS}, open('scaler.json', 'w'), indent=1)
print('train', X_train.shape, ' test', X_test.shape, ' -> scaler.json saved')

def build(hidden):
    layers = [tf.keras.Input(shape=(len(FEAT_NAMES),))]
    layers += [tf.keras.layers.Dense(h, activation='relu') for h in hidden]
    layers += [tf.keras.layers.Dense(len(SPELLS), activation='softmax')]
    m = tf.keras.Sequential(layers)
    m.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

tf.keras.utils.set_random_seed(SEED)
model = build([16, 8])
model.summary()
n_params = model.count_params()
print(f'\nTOTAL PARAMETERS = {n_params}  ->  under Snape\'s 2,000 limit: {n_params <= 2000}')
hist = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=150, batch_size=16, verbose=0)
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f'Test accuracy: {acc*100:.1f} %')

plt.figure(figsize=(9, 3))
plt.subplot(1, 2, 1); plt.plot(hist.history['loss'], label='train'); plt.plot(hist.history['val_loss'], label='test'); plt.title('loss'); plt.legend()
plt.subplot(1, 2, 2); plt.plot(hist.history['accuracy']); plt.plot(hist.history['val_accuracy']); plt.title('accuracy')
plt.tight_layout(); plt.show()

probs_test = model.predict(X_test, verbose=0); y_pred = probs_test.argmax(1)
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred, labels=range(4)), display_labels=SPELLS).plot(cmap='Blues')
plt.title('Where does the wand fail? (rows = true, cols = predicted)'); plt.xticks(rotation=30); plt.show()
print(classification_report(y_test, y_pred, target_names=SPELLS, labels=range(4), zero_division=0))

# Where do the 2,000 parameters go?  (weights + biases per layer)
for l in model.layers:
    w = l.get_weights()
    print(f'{l.name:10s} {str(w[0].shape):10s} weights={w[0].size:4d}  biases={w[1].size:3d}  total={l.count_params()}')

# What if Snape allowed only 500?  Drop the second hidden layer and shrink the first.
tf.keras.utils.set_random_seed(SEED)
small = build([12]); small.fit(X_train, y_train, epochs=150, batch_size=16, verbose=0)
print(f'\n500-budget model: {small.count_params()} params, test accuracy {small.evaluate(X_test, y_test, verbose=0)[1]*100:.1f} %')


I, E = SPELLS.index('idle'), SPELLS.index('expelliarmus')
def cautious(p, thr=0.95):
    out = p.argmax(1).copy()
    weak = (out == E) & (p[:, E] < thr)
    p2 = p.copy(); p2[:, E] = -1
    out[weak] = p2[weak].argmax(1)
    return out


rng = np.random.default_rng(SEED)
idle_noisy = []
for k in range(200):
    d = raw['idle'].copy(); s0 = rng.integers(0, len(d) - win)
    w = d[['x', 'y', 'z']].values[s0:s0 + win] + rng.normal(0, rng.uniform(0.5, 4), (win, 3))
    w = np.c_[w, np.linalg.norm(w, axis=1)]
    idle_noisy.append(window_features(w))
p_noisy = model.predict(norm(np.array(idle_noisy)), verbose=0)
for name, pr in [('plain argmax', p_noisy.argmax(1)), ('cautious rule', cautious(p_noisy))]:
    print(f'{name:14s}: shaky-idle -> expelliarmus in {np.mean(pr == E)*100:5.1f} % of cases')
print('what shaky idle is called (idle/protego/expelliarmus/leviosa):', np.bincount(p_noisy.argmax(1), minlength=4))
for name, pr in [('plain argmax', y_pred), ('cautious rule', cautious(probs_test))]:
    print(f'{name:14s}: normal test accuracy {np.mean(pr == y_test)*100:.1f} %')

def run_stream(df, keras_model, step_s=0.25):
    X, T = make_windows(df, step=int(step_s * FS), trim=0)
    return T, keras_model.predict(norm(X), verbose=0)

def smooth(pred, k=5):   # majority vote over the last k decisions
    return np.array([np.bincount(pred[max(0, i - k + 1):i + 1], minlength=4).argmax() for i in range(len(pred))])

def plot_duel(df, T, P, title):
    raw_pred, sm = P.argmax(1), smooth(P.argmax(1))
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(df.t, df.a, lw=.6, c='gray'); ax[0].set_ylabel('|a| m/s²'); ax[0].set_title(title)
    for i, s in enumerate(SPELLS): ax[1].plot(T, P[:, i], label=s)
    ax[1].set_ylabel('probability'); ax[1].legend(ncol=4, fontsize=8)
    ax[2].step(T, raw_pred, where='mid', alpha=.4, label='raw'); ax[2].step(T, sm, where='mid', lw=2, label='smoothed (vote of 5)')
    ax[2].set_yticks(range(4)); ax[2].set_yticklabels(SPELLS); ax[2].legend(); ax[2].set_xlabel('time (s)')
    plt.tight_layout(); plt.show()
    return raw_pred, sm

T_d, P_d = run_stream(duel, model)
raw_pred_d, sm_d = plot_duel(duel, T_d, P_d, 'MY duel: what the wand believed, moment by moment')


seg, start = [], T_d[0]
for i in range(1, len(sm_d) + 1):
    if i == len(sm_d) or sm_d[i] != sm_d[i - 1]:
        seg.append([round(start, 2), round(T_d[i - 1], 2), SPELLS[sm_d[i - 1]]])
        if i < len(sm_d): start = T_d[i]
print(pd.DataFrame(seg, columns=['from_s', 'to_s', 'wand says']).to_string(index=False))
flips = np.sum(np.diff(raw_pred_d) != 0); print(f'\nraw decision changes: {flips}   after smoothing: {np.sum(np.diff(sm_d) != 0)}')


DUEL_TRUTH = [(0, 7, 'idle'), (7, 15, 'expelliarmus'), (15, 23, 'leviosa'), (23, 32, 'protego'), (32, 46, 'leviosa')]
if DUEL_TRUTH:
    truth = np.full(len(T_d), -1)
    for a, b, s in DUEL_TRUTH: truth[(T_d >= a) & (T_d < b)] = SPELLS.index(s)
    m = truth >= 0
    print(f'duel accuracy raw {np.mean(raw_pred_d[m]==truth[m])*100:.1f} %, smoothed {np.mean(sm_d[m]==truth[m])*100:.1f} %')
    ConfusionMatrixDisplay(confusion_matrix(truth[m], raw_pred_d[m], labels=range(4)), display_labels=SPELLS).plot(cmap='Oranges')
    plt.title('Duel confusion (labelled part only)'); plt.xticks(rotation=30); plt.show()
    # Why? compare what idle looked like in training vs in the duel
    seg_idle = duel[(duel.t > 2) & (duel.t < 7)].a
    print(f'idle in TRAINING: mean |a| = {raw["idle"].a.mean():.3f} m/s²   idle in DUEL: mean |a| = {seg_idle.mean():.3f} m/s²'
          f'  ({seg_idle.mean()/raw["idle"].a.mean():.0f}x bigger)')


# Otherwise build a STAND-IN "stranger": same moves, but a different grip (phone rotated 90° in the hand),
# casting 30 % faster and 40 % gentler — the typical ways two people differ.
if FILES['partner']:
    partner = load_phyphox(FILES['partner']); who = 'PARTNER duel (real file)'
elif FILES['duel_zip']:
    partner = load_phyphox_zip(FILES['duel_zip'], FS)
    who = 'STRANGER duel: Duel.zip (iPhone, 100 Hz, gravity removed, resampled to training rate)'
else:
    p = duel.copy()
    p['x'], p['y'] = duel['y'].values, -duel['x'].values       # different grip
    p[['x', 'y', 'z']] *= 0.6                                   # gentler caster
    p['t'] = p['t'] / 1.3                                       # faster caster
    p['a'] = np.linalg.norm(p[['x', 'y', 'z']].values, axis=1)
    partner, who = p, 'STAND-IN partner (rotated grip, 30 % faster, 40 % gentler) — replace with real file'
T_p, P_p = run_stream(partner, model)
raw_pred_p, sm_p = plot_duel(partner, T_p, P_p, who)

# Evidence: compare the feature ranges the model was trained on with what the partner produced
Xp, _ = make_windows(partner, trim=0); Xm, _ = make_windows(duel, trim=0)
cmp_ = pd.DataFrame({'train mean': mu, 'my duel': Xm.mean(0), 'partner': Xp.mean(0)}, index=FEAT_NAMES)
cmp_['partner shift (in train std)'] = ((Xp.mean(0) - mu) / sd).round(2)
print(cmp_.loc[['x_mean', 'x_std', 'y_std', 'z_std', 'mag_mean', 'mag_std', 'x_zcr']].round(2))
share = lambda p: dict(zip(SPELLS, [round(float(v), 1) for v in np.bincount(p, minlength=4) / len(p) * 100]))
print('share of time per spell (%)  my duel :', share(sm_d))
print('share of time per spell (%)  partner :', share(sm_p))
print(f'\nconfidence: my duel mean max-prob {P_d.max(1).mean():.2f}  vs partner {P_p.max(1).mean():.2f}')

def rep_data():   # real spell windows to calibrate INT8 ranges
    for x in X_train[:200]: yield [x[None, :]]

def convert(kind, rep=rep_data):
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    if kind == 'float16':
        c.optimizations = [tf.lite.Optimize.DEFAULT]; c.target_spec.supported_types = [tf.float16]
    elif kind == 'dynamic':
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    elif kind == 'int8':
        c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    return c.convert()

def tfl_predict(blob, X):
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out, times = [], []
    for x in X:
        x = x[None, :]
        if i['dtype'] == np.int8:
            s, z = i['quantization']; x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i['index'], x); t0 = time.perf_counter(); it.invoke(); times.append(time.perf_counter() - t0)
        y = it.get_tensor(o['index'])[0]
        if o['dtype'] == np.int8:
            s, z = o['quantization']; y = (y.astype(np.float32) - z) * s
        out.append(y)
    return np.array(out), np.mean(times[5:]) * 1000

VERSIONS = [('Float32', 'float32', '32'), ('Float16', 'float16', '16'),
            ('Dynamic range', 'dynamic', '8 (weights only)'), ('Full INT8', 'int8', '8')]
blobs, table, per_class = {}, [], {}
for name, kind, bits in VERSIONS:
    b = convert(kind); blobs[name] = b
    open(f'wand_{kind}.tflite', 'wb').write(b)
    p, lat = tfl_predict(b, X_test); pr = p.argmax(1)
    per_class[name] = [np.mean(pr[y_test == k] == k) * 100 for k in range(4)]
    table.append([name, bits, round(len(b) / 1024, 2), round(np.mean(pr == y_test) * 100, 1), round(lat, 4),
                  'YES' if len(b) <= 20 * 1024 else 'NO'])
T5 = pd.DataFrame(table, columns=['Model', 'Bits per weight', 'Size (KB)', 'Accuracy (%)', 'Avg latency (ms)', 'Fits 20 KB core?'])
print(f'Keras model accuracy for reference: {acc*100:.1f} %'); T5

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].bar(T5.Model, T5['Size (KB)'], color=['#888', '#5a9', '#58c', '#c75']); ax[0].axhline(20, c='r', ls='--', label='20 KB core')
ax[0].set_ylabel('KB'); ax[0].set_title('Size'); ax[0].legend()
pd.DataFrame(per_class, index=SPELLS).T.plot.bar(ax=ax[1], rot=0); ax[1].set_title('Per-spell accuracy (%)'); ax[1].set_ylim(0, 105)
plt.tight_layout(); plt.show()
print(pd.DataFrame(per_class, index=SPELLS).T.round(1))

# The test set is too easy to separate the versions, so also compare them on the 40 s DUEL stream:
Xd_stream, _ = make_windows(duel, step=int(0.25 * FS), trim=0); Xd_stream = norm(Xd_stream)
ref = tfl_predict(blobs['Float32'], Xd_stream)[0].argmax(1)
for name in blobs:
    p, _ = tfl_predict(blobs[name], Xd_stream); d = p.argmax(1) != ref
    print(f'{name:14s}: duel decisions that differ from Float32 = {d.sum():2d} / {len(ref)}'
          f'   changed spells: {[SPELLS[i] for i in np.unique(ref[d])]}')

# Fred & George's prank: calibrate INT8 with random noise instead of real spells
def rep_noise():
    rng = np.random.default_rng(0)
    for _ in range(200): yield [rng.uniform(-0.05, 0.05, (1, len(FEAT_NAMES))).astype(np.float32)]
prank = convert('int8', rep=rep_noise)
p_pr, _ = tfl_predict(prank, X_test)
it = tf.lite.Interpreter(model_content=prank); it.allocate_tensors()
print('prank model input scale/zero-point :', it.get_input_details()[0]['quantization'])
it2 = tf.lite.Interpreter(model_content=blobs['Full INT8']); it2.allocate_tensors()
print('honest model input scale/zero-point:', it2.get_input_details()[0]['quantization'])
print(f"\nhonest INT8 accuracy {T5.iloc[3]['Accuracy (%)']} %   vs   noise-calibrated INT8 accuracy {np.mean(p_pr.argmax(1)==y_test)*100:.1f} %")
print('prank predictions per class:', np.bincount(p_pr.argmax(1), minlength=4), '(order:', SPELLS, ')')

it = tf.lite.Interpreter(model_content=blobs['Full INT8']); it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
s_in, z_in = inp['quantization']; s_out, z_out = out['quantization']
print(f'INPUT : dtype={inp["dtype"].__name__}  scale={s_in:.6f}  zero_point={z_in}')
print(f'OUTPUT: dtype={out["dtype"].__name__}  scale={s_out:.6f}  zero_point={z_out}')
print('\nweights inside the model (int8 tensors and their scales):')
for d in it.get_tensor_details():
    q = d['quantization_parameters']
    if d['dtype'] == np.int8 and len(q['scales']) and len(d['shape']) == 2:
        print(f"  {d['name'][:45]:45s} shape={d['shape']}  scales(first 3)={np.round(q['scales'][:3], 5)}")

# Transfigure ONE real value from MY duel by hand
k = len(T_d) // 3                               # a window a third of the way into the duel
Xs, Ts = make_windows(duel, step=int(0.25 * FS), trim=0)   # same windows as the duel timeline
x_win = norm(Xs[k:k+1])[0]                      # its 23 normalised numbers
j = FEAT_NAMES.index('mag_mean'); x = x_win[j]
q_hand = int(np.clip(np.round(x / s_in) + z_in, -128, 127))
x_back = (q_hand - z_in) * s_in
print(f'duel window at t={T_d[k]:.2f}s, feature mag_mean (normalised) x = {x:.5f}')
print(f'step 1  x / scale          = {x:.5f} / {s_in:.6f} = {x/s_in:.3f}')
print(f'step 2  round + zero_point = {np.round(x/s_in):.0f} + ({z_in}) = {np.round(x/s_in)+z_in:.0f}')
print(f'step 3  clip to [-128,127] -> q = {q_hand}')
print(f'back    (q - zero_point) * scale = ({q_hand} - {z_in}) * {s_in:.6f} = {x_back:.5f}   (error {abs(x-x_back):.5f})')

# PROOF it matches the model: run the model on the hand-quantised window and decode its int8 output by hand
xq = np.clip(np.round(x_win / s_in) + z_in, -128, 127).astype(np.int8)
print('\nhand int8 for this feature == value fed to model:', xq[j] == q_hand)
it.set_tensor(inp['index'], xq[None, :]); it.invoke()
yq = it.get_tensor(out['index'])[0]
y_hand = (yq.astype(np.float32) - z_out) * s_out
print('model int8 output        :', yq)
print('hand-decoded probability :', np.round(y_hand, 3), '->', SPELLS[y_hand.argmax()])
print('float Keras probability  :', np.round(model.predict(x_win[None], verbose=0)[0], 3))

# A value far bigger than anything seen in training
lim_lo, lim_hi = (-128 - z_in) * s_in, (127 - z_in) * s_in
print(f'the INT8 input can only represent normalised values from {lim_lo:.2f} to {lim_hi:.2f}')
print(f'largest |value| in training: {np.abs(X_train).max():.2f}')
for big in [x, 10, 100, 1000]:
    q = int(np.clip(np.round(big / s_in) + z_in, -128, 127))
    print(f'  x={big:9.3f} -> q={q:4d} -> back to {(q - z_in) * s_in:7.3f}')
# Whole-window test: a wild swing 20x stronger than any spell
w = Xs[k:k+1].copy(); w[0, :20] *= 20
xq = np.clip(np.round(norm(w)[0] / s_in) + z_in, -128, 127).astype(np.int8)
it.set_tensor(inp['index'], xq[None]); it.invoke()
p_big = (it.get_tensor(out['index'])[0].astype(np.float32) - z_out) * s_out
print('\nfeatures stuck at 127:', int(np.sum(xq == 127)), 'of', len(xq))
print('wand output for the wild swing:', np.round(p_big, 3), '->', SPELLS[p_big.argmax()])


try:
    from google.colab import files
    for f in ['spell_features.csv', 'wand_int8.tflite', 'scaler.json']: files.download(f)
except Exception:
    print('Files saved in the working folder:', [f for f in os.listdir('.') if f.endswith(('.tflite', '.csv', '.json'))])
