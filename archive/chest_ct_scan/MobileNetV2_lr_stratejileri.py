import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, f1_score

# --- 1) Dataset yolları ve Generator ---
import sys
if 'google.colab' in sys.modules:
    base_dir = "/content/datasets/chest_ct_scan"
else:
    base_dir = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\chest_ct_scan"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "validation")
test_dir = os.path.join(base_dir, "test")

batch_size = 32

train_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    train_dir, target_size=(150, 150), batch_size=batch_size, class_mode='binary')
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    val_dir, target_size=(150, 150), batch_size=batch_size, class_mode='binary')
test_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    test_dir, target_size=(150, 150), batch_size=batch_size, class_mode='binary', shuffle=False)

def build_model(trainable=False):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(150, 150, 3))
    base_model.trainable = trainable
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)
    return Model(inputs=base_model.input, outputs=output), base_model

results = {}
epochs = 15

# --- Strateji 1: 0.001 -> 1e-5 (2 Aşamalı: Freeze + Fine Tune) ---
print("\n=== Strateji 1: 2 Aşamalı (Freeze + Fine Tune) ===")
model, base = build_model(trainable=False)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_gen, epochs=10, validation_data=val_gen, verbose=0) # Aşama 1

base.trainable = True # Aşama 2
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])
hist1 = model.fit(train_gen, epochs=10, validation_data=val_gen, verbose=0)

test_gen.reset()
y_pred = (model.predict(test_gen, verbose=0) > 0.5).astype("int32").reshape(-1)
results["0.001 -> 1e-5 (2 Aşamalı)"] = {
    "val_acc": max(hist1.history['val_accuracy']),
    "test_acc": accuracy_score(test_gen.classes, y_pred),
    "f1": f1_score(test_gen.classes, y_pred)
}

# --- Strateji 2: 0.0001 (Tüm model açık sabit) ---
print("=== Strateji 2: 0.0001 Sabit (Tüm model açık) ===")
model2, _ = build_model(trainable=True)
model2.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])
hist2 = model2.fit(train_gen, epochs=epochs, validation_data=val_gen, verbose=0)

test_gen.reset()
y_pred2 = (model2.predict(test_gen, verbose=0) > 0.5).astype("int32").reshape(-1)
results["0.0001 (Sabit)"] = {
    "val_acc": max(hist2.history['val_accuracy']),
    "test_acc": accuracy_score(test_gen.classes, y_pred2),
    "f1": f1_score(test_gen.classes, y_pred2)
}

# --- Strateji 3: 1e-5 (Tüm model açık sabit) ---
print("=== Strateji 3: 1e-5 Sabit (Tüm model açık) ===")
model3, _ = build_model(trainable=True)
model3.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])
hist3 = model3.fit(train_gen, epochs=epochs, validation_data=val_gen, verbose=0)

test_gen.reset()
y_pred3 = (model3.predict(test_gen, verbose=0) > 0.5).astype("int32").reshape(-1)
results["1e-5 (Sabit)"] = {
    "val_acc": max(hist3.history['val_accuracy']),
    "test_acc": accuracy_score(test_gen.classes, y_pred3),
    "f1": f1_score(test_gen.classes, y_pred3)
}

print("\n\n" + "="*80)
print(f"{'Öğrenme Oranı Stratejisi':<35} {'Val Doğruluk (%)':<18} {'Test Doğruluk (%)':<18} {'F1 Skoru':<10}")
print("="*80)
for strat, res in results.items():
    v = res['val_acc'] * 100
    t = res['test_acc'] * 100
    f = res['f1']
    print(f"{strat:<35} {v:<18.2f} {t:<18.2f} {f:<10.4f}")
print("="*80)
