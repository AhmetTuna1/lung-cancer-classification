import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# --- 1) Dataset paths & hyperparameters ---
base_dir   = r"C:\Users\oztas\Downloads\archive\lung_cancer_dataset_split"
train_dir  = os.path.join(base_dir, "train")
val_dir    = os.path.join(base_dir, "validation")
test_dir   = os.path.join(base_dir, "test")

img_height, img_width = 224, 224
batch_size           = 32
epochs               = 15

# --- 2) Data generators ---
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
    shuffle=False
)

# --- 3) AlexNet‐style model ---
model = Sequential([
    # 1st conv block
    Conv2D(96, (11,11), strides=4, activation='relu', input_shape=(img_height,img_width,3)),
    BatchNormalization(),
    MaxPooling2D((3,3), strides=2),

    # 2nd conv block
    Conv2D(256, (5,5), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((3,3), strides=2),

    # 3rd, 4th, 5th conv blocks
    Conv2D(384, (3,3), padding='same', activation='relu'),
    Conv2D(384, (3,3), padding='same', activation='relu'),
    Conv2D(256, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((3,3), strides=2),

    # classifier head
    Flatten(),
    Dense(4096, activation='relu'),
    Dropout(0.5),
    Dense(4096, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# --- 4) Train ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    train_gen,
    epochs=epochs,
    validation_data=val_gen,
    callbacks=[early_stop]
)

# --- 5) Evaluate on test set ---
test_loss, test_acc = model.evaluate(test_gen, verbose=1)
print(f"\n[Test Evaluate] Loss: {test_loss:.4f}   Accuracy: {test_acc:.4f}")

# --- 6) Predictions & sklearn metrics ---
test_gen.reset()
probs  = model.predict(test_gen, verbose=1)
y_pred = (probs > 0.5).astype("int32").reshape(-1)
y_true = test_gen.classes

acc_score    = accuracy_score(y_true, y_pred)
prec_score   = precision_score(y_true, y_pred)
rec_score    = recall_score(y_true, y_pred)
f1_score_val = f1_score(y_true, y_pred)

print("\n[sklearn metrics]")
print(f"Accuracy : {acc_score:.4f}")
print(f"Precision: {prec_score:.4f}")
print(f"Recall   : {rec_score:.4f}")
print(f"F1 Score : {f1_score_val:.4f}\n")

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=['Cancer','Normal']))

print("Confusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)

# --- 7) Plot training history ---
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
