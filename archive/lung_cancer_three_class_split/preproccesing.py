import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img, array_to_img
import numpy as np

# 🔧 Klasör yolları
original_train_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_split\train"
augmented_train_dir = r"C:\Users\oztas\Downloads\archive\augmented_dataset\train"

# 🔄 Çoğaltma sayısı (her görüntüden kaç tane üretilecek)
augment_count = 5

# 🔧 Augmentation tanımı
augmentor = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# 🚀 Sınıfları tara (lung_aca, lung_n, lung_scc)
for class_name in os.listdir(original_train_dir):
    class_path = os.path.join(original_train_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    save_path = os.path.join(augmented_train_dir, class_name)
    os.makedirs(save_path, exist_ok=True)

    # 🔍 Görüntüleri tara
    for fname in os.listdir(class_path):
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(class_path, fname)
        image = load_img(img_path, target_size=(224, 224))
        image_array = img_to_array(image)
        image_array = image_array.reshape((1,) + image_array.shape)

        # 🔁 augment_count kadar yeni görüntü üret
        i = 0
        for batch in augmentor.flow(image_array, batch_size=1, save_to_dir=save_path, save_prefix='aug', save_format='jpg'):
            i += 1
            if i >= augment_count:
                break

print("✅ Görüntü çoğaltma tamamlandı. Sonuçlar 'augmented_dataset/train' klasöründe.")
