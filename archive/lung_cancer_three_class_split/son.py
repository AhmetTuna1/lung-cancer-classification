import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array, save_img
import numpy as np

# Giriş ve çıkış klasörleri
base_input_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_split"
base_output_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_preprocessed"

# Hedef boyut
target_size = (224, 224)

# Her split klasörünü işle (train, validation, test)
splits = ["train", "validation", "test"]

for split in splits:
    split_input_path = os.path.join(base_input_dir, split)
    split_output_path = os.path.join(base_output_dir, split)
    
    for class_name in os.listdir(split_input_path):
        class_input_path = os.path.join(split_input_path, class_name)
        class_output_path = os.path.join(split_output_path, class_name)
        os.makedirs(class_output_path, exist_ok=True)

        # Görüntüleri işle
        count = 0
        for fname in os.listdir(class_input_path):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                img_path = os.path.join(class_input_path, fname)
                img = load_img(img_path, target_size=target_size)
                img_array = img_to_array(img) / 255.0  # normalize
                output_img_path = os.path.join(class_output_path, fname)
                save_img(output_img_path, img_array)
                count += 1
        
        print(f"{split}/{class_name} klasörü: {count} görüntü işlendi.")

print("\n📊 --- ÖN İŞLEME BİTTİ, ŞİMDİ GÖRÜNTÜ SAYILARI HESAPLANIYOR ---\n")

# Sayım işlemi
for split in splits:
    split_path = os.path.join(base_output_dir, split)
    total = 0
    print(f"[{split.upper()}]")
    for class_name in os.listdir(split_path):
        class_path = os.path.join(split_path, class_name)
        count = len([f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        print(f"  {class_name}: {count} görüntü")
        total += count
    print(f"  Toplam: {total} görüntü\n")
