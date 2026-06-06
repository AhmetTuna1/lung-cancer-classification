import os
import time
import numpy as np
import matplotlib.pyplot as plt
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

img_height, img_width = 150, 150
batch_size = 32

train_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    train_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='binary')
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    val_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='binary')
test_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    test_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='binary', shuffle=False)

def build_model():
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)
    return Model(inputs=base_model.input, outputs=output)

optimizers_dict = {
    "Adam": tf.keras.optimizers.Adam(learning_rate=0.001),
    "SGD": tf.keras.optimizers.SGD(learning_rate=0.001, momentum=0.9),
    "Nadam": tf.keras.optimizers.Nadam(learning_rate=0.001),
    "RMSprop": tf.keras.optimizers.RMSprop(learning_rate=0.001)
}

results = {}

for opt_name, opt in optimizers_dict.items():
    print(f"\n{'='*40}")
    print(f"Eğitim başlıyor: Optimizer = {opt_name}")
    print(f"{'='*40}")
    
    model = build_model()
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    start_time = time.time()
    history = model.fit(train_gen, epochs=15, validation_data=val_gen, callbacks=[early_stop], verbose=1)
    end_time = time.time()
    
    # Test Değerlendirme
    val_acc = max(history.history['val_accuracy'])
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    
    test_gen.reset()
    y_pred = (model.predict(test_gen, verbose=0) > 0.5).astype("int32").reshape(-1)
    f1 = f1_score(test_gen.classes, y_pred)
    
    results[opt_name] = {
        'val_acc': val_acc,
        'test_acc': test_acc,
        'f1_score': f1,
        'time': end_time - start_time
    }

print("\n\n" + "="*60)
print(f"{'Optimizasyon Algoritması':<25} {'Val Doğruluk (%)':<18} {'Test Doğruluk (%)':<18} {'F1 Skoru':<10}")
print("="*60)
for opt_name, res in results.items():
    v = res['val_acc'] * 100
    t = res['test_acc'] * 100
    f = res['f1_score']
    print(f"{opt_name:<25} {v:<18.2f} {t:<18.2f} {f:<10.4f}")
print("="*60)
