import os
import shutil
import random

# 📁 Orijinal klasörlerin ortak üst dizini
base_input_dir = r"C:\Users\oztas\Downloads\archive\lung_colon_image_set\lung_image_sets"

# 📁 Çekmek istediğimiz üç sınıfın klasör adları
class_names = ["lung_n", "lung_aca", "lung_scc"]

# 📁 Yeni çıkış dizini (lung_cancer_dataset_split dışında)
base_output_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_split"

# 📁 Bölümler
splits = ["train", "validation", "test"]

# 📊 Oranlar
train_ratio = 0.7
val_ratio   = 0.2
test_ratio  = 0.1

# 🔨 Çıkış klasörlerini oluştur
for split in splits:
    for cls in class_names:
        os.makedirs(os.path.join(base_output_dir, split, cls), exist_ok=True)

# 📜 Listeyi bölecek yardımcı fonksiyon
def split_list(file_list, train_ratio, val_ratio):
    total = len(file_list)
    train_end = int(total * train_ratio)
    val_end   = train_end + int(total * val_ratio)
    return (
        file_list[:train_end], 
        file_list[train_end:val_end], 
        file_list[val_end:]
    )

# 🚚 Her sınıf için dosyaları karıştır, böl ve kopyala
for cls in class_names:
    src_dir = os.path.join(base_input_dir, cls)
    images = [
        os.path.join(src_dir, f)
        for f in os.listdir(src_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    random.shuffle(images)
    
    train_files, val_files, test_files = split_list(images, train_ratio, val_ratio)
    
    for split_name, files in zip(splits, (train_files, val_files, test_files)):
        for src_path in files:
            dst_dir = os.path.join(base_output_dir, split_name, cls)
            shutil.copy(src_path, os.path.join(dst_dir, os.path.basename(src_path)))

print("Veri seti üç sınıf halinde, %70/%20/%10 oranında yeni klasöre kopyalandı.")
