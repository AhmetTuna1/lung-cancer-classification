import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# --- 1) Dataset yolları ve Hiperparametreler ---
import sys
if 'google.colab' in sys.modules:
    base_dir = "/content/datasets/chest_ct_scan"
else:
    base_dir = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\chest_ct_scan"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "validation")
test_dir = os.path.join(base_dir, "test")

img_height, img_width = 150, 150
batch_size = 32
epochs = 50

# --- 2) Data Generators ---
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = train_datagen.flow_from_directory(train_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='binary')
val_gen = val_datagen.flow_from_directory(val_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='binary')
test_gen = test_datagen.flow_from_directory(test_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='binary', shuffle=False)

# --- 3) Model Mimarisi (MobileNetV2 Transfer Learning) ---
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))
base_model.trainable = False  # Önce dondur

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# Aşama 1: Sadece Classifier Eğitimi
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("\n--- Aşama 1: Classifier Eğitimi ---")
history_1 = model.fit(train_gen, epochs=20, validation_data=val_gen, callbacks=[early_stop])

# Aşama 2: Fine Tuning (Tüm Modeli Eğit)
print("\n--- Aşama 2: Fine-Tuning (Tüm model açık) ---")
base_model.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
early_stop_ft = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)

history_2 = model.fit(train_gen, epochs=30, validation_data=val_gen, callbacks=[early_stop_ft, reduce_lr])

# --- 4) Test ve Değerlendirme ---
test_loss, test_acc = model.evaluate(test_gen, verbose=1)
print(f"\n[Test Sonucu] Kayıp: {test_loss:.4f} | Doğruluk: {test_acc:.4f}")

test_gen.reset()
probs = model.predict(test_gen, verbose=1)
y_pred = (probs > 0.5).astype("int32").reshape(-1)
y_true = test_gen.classes

print("\n--- SKLEARN METRİKLERİ ---")
print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall   : {recall_score(y_true, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_true, y_pred):.4f}")

class_names = list(test_gen.class_indices.keys())
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# --- 5) Grafikler ---
# İki aşamalı eğitimi birleştirip çizme
acc = history_1.history['accuracy'] + history_2.history['accuracy']
val_acc = history_1.history['val_accuracy'] + history_2.history['val_accuracy']
loss = history_1.history['loss'] + history_2.history['loss']
val_loss = history_1.history['val_loss'] + history_2.history['val_loss']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Eğitim Doğruluğu')
plt.plot(val_acc, label='Doğrulama Doğruluğu')
plt.axvline(x=len(history_1.history['accuracy'])-1, color='r', linestyle='--', label='Fine-Tuning Başlangıcı')
plt.title('Doğruluk Eğrisi (MobileNetV2)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Eğitim Kaybı')
plt.plot(val_loss, label='Doğrulama Kaybı')
plt.axvline(x=len(history_1.history['loss'])-1, color='r', linestyle='--', label='Fine-Tuning Başlangıcı')
plt.title('Kayıp Eğrisi (MobileNetV2)')
plt.legend()
plt.tight_layout()
plt.show()
