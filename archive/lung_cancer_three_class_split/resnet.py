import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import ResNet50, resnet50
from sklearn.metrics import classification_report, confusion_matrix

# --- 1) Dataset paths ---
base_dir  = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_split"
train_dir = os.path.join(base_dir, "train")
val_dir   = os.path.join(base_dir, "validation")
test_dir  = os.path.join(base_dir, "test")

# --- 2) Hyperparameters ---
img_size   = (224, 224)
batch_size = 32
epochs     = 20

# --- 3) Data generators (ResNet50 preprocessing) ---
train_datagen = ImageDataGenerator(
    preprocessing_function=resnet50.preprocess_input,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(preprocessing_function=resnet50.preprocess_input)
test_datagen = ImageDataGenerator(preprocessing_function=resnet50.preprocess_input)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)
test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# Sınıf isimlerini alalım
class_indices = train_gen.class_indices
class_names   = [None] * len(class_indices)
for name, idx in class_indices.items():
    class_names[idx] = name
print("Classes (index → name):", class_names)

# --- 4) Model: ResNet50 base + custom head ---
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(*img_size, 3)
)
base_model.trainable = False   # Önce sadece head'i eğit

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
outputs = Dense(len(class_names), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# --- 5) EarlyStopping ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# --- 6) Train ---
history = model.fit(
    train_gen,
    epochs=epochs,
    validation_data=val_gen,
    callbacks=[early_stop]
)

# --- 7) Evaluate on test set ---
test_loss, test_acc = model.evaluate(test_gen, verbose=1)
print(f"\n[Test] Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")

# --- 8) Predictions & Metrics ---
probs  = model.predict(test_gen, verbose=1)
y_pred = np.argmax(probs, axis=1)
y_true = test_gen.classes

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# --- 9) Plot accuracy & loss curves ---
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
