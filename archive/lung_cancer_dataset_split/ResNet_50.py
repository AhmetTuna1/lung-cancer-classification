import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, resnet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# --- 1) Dataset paths & hyperparameters ---
base_dir   = r"C:\\Users\\oztas\\Downloads\\archive\\lung_cancer_dataset_split"
train_dir  = os.path.join(base_dir, "train")
val_dir    = os.path.join(base_dir, "validation")
test_dir   = os.path.join(base_dir, "test")

img_size   = (224, 224)
batch_size = 32
epochs     = 20

# --- 2) Data generators with ResNet50 preprocessing ---
preprocess_fn = resnet50.preprocess_input

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_fn,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)
test_datagen= ImageDataGenerator(preprocessing_function=preprocess_fn)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary'
)
test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)

# --- 3) Build ResNet-50 based model ---
base_model = ResNet50(
    include_top=False,
    weights='imagenet',
    input_shape=(*img_size, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --- 4) Train ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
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
probs   = model.predict(test_gen, verbose=1)
y_pred  = (probs > 0.5).astype("int32").reshape(-1)
y_true  = test_gen.classes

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
