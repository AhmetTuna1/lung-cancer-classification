# Lung Cancer Classification CNN

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# --- 1) Dataset paths ---
base_dir    = r"C:\\Users\\oztas\\Downloads\\archive\\lung_cancer_dataset_split"
train_dir   = os.path.join(base_dir, "train")
val_dir     = os.path.join(base_dir, "validation")
test_dir    = os.path.join(base_dir, "test")

# --- 2) Hyperparameters ---
img_height, img_width = 224, 224
batch_size           = 32
epochs               = 30

# --- 3) Data generators ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen  = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary'
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary'
)
test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False   # tahminleri doğru eşleştirmek için shuffle=False
)

# --- 4) Model mimarisi ---
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(img_height, img_width, 3)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 5) Early stopping ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# --- 6) Modeli eğit ---
history = model.fit(
    train_gen,
    epochs=epochs,
    validation_data=val_gen,
    callbacks=[early_stop]
)

# --- 7) Test seti üzerinde evaluate() ile temel metrik ---
test_loss, test_acc = model.evaluate(test_gen, verbose=1)
print(f"\n[Evaluate] Test Loss: {test_loss:.4f}   Test Accuracy: {test_acc:.4f}")

# --- 8) Tahminleri al, gerçek etiketlerle karşılaştır ---
test_gen.reset()
probs = model.predict(test_gen, verbose=1)
y_pred = (probs > 0.5).astype("int32").reshape(-1)
y_true = test_gen.classes

# --- 9) sklearn ile detaylı metrikler ---
acc_score    = accuracy_score(y_true, y_pred)
prec_score   = precision_score(y_true, y_pred)
rec_score    = recall_score(y_true, y_pred)
f1_score_val = f1_score(y_true, y_pred)

print("\n[sklearn] Test Accuracy : {:.4f}".format(acc_score))
print("[sklearn] Test Precision: {:.4f}".format(prec_score))
print("[sklearn] Test Recall   : {:.4f}".format(rec_score))
print("[sklearn] Test F1 Score : {:.4f}".format(f1_score_val))

# --- 10) Sınıflandırma raporu ve confusion matrix ---
class_names = ['Cancer', 'Normal']  # test_gen.class_indices sıralamasına göre
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# --- 11) Eğitim performansını görselleştir ---
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()

plt.tight_layout()
plt.show()
