import sys, numpy as np, tensorflow as tf
import matplotlib.pyplot as plt, pandas as pd, collections
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    import subprocess
    subprocess.run([sys.executable,'-m','pip','install','-q','fiftyone','pycocotools'])
IMG_SIZE = 160          # our assigned resolution
PERSON_AREA_THRESH = 0.005   # person if total person-box area > 0.5% of image
N_IMAGES = 2000
np.random.seed(0); tf.random.set_seed(0)
print('TF', tf.__version__, '| Colab:', IN_COLAB)

def load_coco_vww(n=N_IMAGES):
    import fiftyone.zoo as foz
    ds = foz.load_zoo_dataset('coco-2017', split='validation', max_samples=n,
                              label_types=['detections'], dataset_name=f'vww{n}')
    paths, labels = [], []
    for s in ds:
        area = 0.0
        if s.ground_truth:
            for d in s.ground_truth.detections:            # bbox = [x,y,w,h] relative (0-1)
                if d.label == 'person':
                    area += d.bounding_box[2] * d.bounding_box[3]
        labels.append(1 if area > PERSON_AREA_THRESH else 0)
        paths.append(s.filepath)
    return paths, np.array(labels)

def load_images(paths):
    out = np.zeros((len(paths), IMG_SIZE, IMG_SIZE, 3), 'float32')
    for i, p in enumerate(paths):
        img = tf.keras.utils.load_img(p, target_size=(IMG_SIZE, IMG_SIZE))
        out[i] = tf.keras.utils.img_to_array(img)
    return tf.keras.applications.mobilenet.preprocess_input(out)   # scales to [-1, 1]

try:
    paths, y = load_coco_vww()
    X = load_images(paths)
    MODE = 'COCO'
except Exception as e:
    print('[offline] COCO/FiftyOne unavailable -> synthetic smoke-test data:', type(e).__name__)
    def synth(n):
        X = np.random.rand(n, IMG_SIZE, IMG_SIZE, 3).astype('float32') * 0.4
        yy = np.random.randint(0, 2, n)
        for i in range(n):
            if yy[i]:
                h, w = np.random.randint(40,90), np.random.randint(30,70)
                r, c = np.random.randint(0,IMG_SIZE-h), np.random.randint(0,IMG_SIZE-w)
                X[i, r:r+h, c:c+w, :] = np.random.rand()*0.5 + 0.5
        return X*2-1, yy
    X, y = synth(750); MODE = 'SYNTHETIC'
print('mode =', MODE, '| images =', len(y))

# class balance, then undersample the majority class to ~50/50
print('raw counts:', dict(collections.Counter(y.tolist())))
i0, i1 = np.where(y==0)[0], np.where(y==1)[0]
k = min(len(i0), len(i1)); np.random.shuffle(i0); np.random.shuffle(i1)
keep = np.concatenate([i0[:k], i1[:k]]); np.random.shuffle(keep)
Xb, yb = X[keep], y[keep]
s = int(0.8*len(yb)); Xtr, ytr, Xva, yva = Xb[:s], yb[:s], Xb[s:], yb[s:]
plt.figure(figsize=(4,3))
plt.bar(['not-person','person'], [int((yb==0).sum()), int((yb==1).sum())], color=['#5B8FF9','#F6BD16'])
plt.title(f'Balanced classes ({MODE})'); plt.ylabel('count'); plt.tight_layout(); plt.show()
print('train:', len(ytr), '| val:', len(yva))

EPOCHS = 8
def train(m):
    m.compile('adam', 'sparse_categorical_crossentropy', metrics=['accuracy'])
    return m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=32, verbose=2).history

scratch = tf.keras.applications.MobileNet((IMG_SIZE,IMG_SIZE,3), alpha=0.25, weights=None, classes=2)
h_scratch = train(scratch)

def build_pretrained():
    try:
        base = tf.keras.applications.MobileNet((IMG_SIZE,IMG_SIZE,3), alpha=0.25,
                                               weights='imagenet', include_top=False)
    except Exception:
        print('[offline] imagenet weights unavailable -> random init')
        base = tf.keras.applications.MobileNet((IMG_SIZE,IMG_SIZE,3), alpha=0.25,
                                               weights=None, include_top=False)
    base.trainable = False
    return tf.keras.Sequential([base,
                                tf.keras.layers.GlobalAveragePooling2D(),
                                tf.keras.layers.Dense(2, activation='softmax')])
pre = build_pretrained(); h_pre = train(pre)

fig, ax = plt.subplots(1, 2, figsize=(8,3))
ax[0].plot(h_scratch['val_accuracy'], label='scratch', color='#5B8FF9')
ax[0].plot(h_pre['val_accuracy'], label='pretrained', color='#F6BD16'); ax[0].set_title('val accuracy')
ax[1].plot(h_scratch['val_loss'], label='scratch', color='#5B8FF9')
ax[1].plot(h_pre['val_loss'], label='pretrained', color='#F6BD16'); ax[1].set_title('val loss')
for a in ax: a.set_xlabel('epoch'); a.legend()
plt.tight_layout(); plt.show()
accs = {'scratch': max(h_scratch['val_accuracy']), 'pretrained': max(h_pre['val_accuracy'])}
print('best val acc:', {k: round(v,3) for k,v in accs.items()})

def to_int8_kb(m):
    def rep():
        for i in range(min(100, len(Xtr))):
            yield [Xtr[i:i+1].astype('float32')]
    c = tf.lite.TFLiteConverter.from_keras_model(m)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    b = c.convert(); return b, len(b)/1024

b1, kb_scratch = to_int8_kb(scratch); open('vww_scratch_int8.tflite','wb').write(b1)
b2, kb_pre     = to_int8_kb(pre);     open('vww_pretrained_int8.tflite','wb').write(b2)
print(f'from-scratch: {kb_scratch:.1f} KB | pretrained: {kb_pre:.1f} KB')

rows = [
 ['from-scratch',        IMG_SIZE, round(accs['scratch']*100,1),    round(kb_scratch,1), 'Y' if kb_scratch<250 else 'N'],
 ['imagenet-pretrained', IMG_SIZE, round(accs['pretrained']*100,1), round(kb_pre,1),     'Y' if kb_pre<250 else 'N'],
]
df = pd.DataFrame(rows, columns=['Model','Resolution','Accuracy %','Model Size KB','Fits 250 KB?'])
df.to_csv('results_table.csv', index=False)
df
