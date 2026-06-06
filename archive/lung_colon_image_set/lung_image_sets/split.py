import os
import shutil
import random

# 📁 Orijinal klasörlerin yolları
lung_n_dir = r"C:\Users\oztas\Downloads\archive\lung_colon_image_set\lung_image_sets\lung_n"
lung_aca_dir = r"C:\Users\oztas\Downloads\archive\lung_colon_image_set\lung_image_sets\lung_aca"
lung_scc_dir = r"C:\Users\oztas\Downloads\archive\lung_colon_image_set\lung_image_sets\lung_scc"

# 📁 Yeni klasör yolu
base_output_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_dataset_split"

# 📁 Eğitim, doğrulama ve test klasör isimleri
splits = ["train", "validation", "test"]
classes = ["Cancer", "Normal"]

# 📦 Eğitim, Doğrulama, Test oranları
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# 🔨 Klasörleri oluştur
for split in splits:
    for cls in classes:
        path = os.path.join(base_output_dir, split, cls)
        os.makedirs(path, exist_ok=True)

# 📜 Cancer görüntülerini birleştir
cancer_images = []
for folder in [lung_aca_dir, lung_scc_dir]:
    cancer_images.extend([os.path.join(folder, fname) for fname in os.listdir(folder) if fname.lower().endswith(('.png', '.jpg', '.jpeg'))])

# 📜 Normal görüntüleri al
normal_images = [os.path.join(lung_n_dir, fname) for fname in os.listdir(lung_n_dir) if fname.lower().endswith(('.png', '.jpg', '.jpeg'))]

# 🔀 Karıştır
random.shuffle(cancer_images)
random.shuffle(normal_images)

# 📊 Listeyi böl
def split_list(file_list, train_ratio, val_ratio):
    total = len(file_list)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return file_list[:train_end], file_list[train_end:val_end], file_list[val_end:]

cancer_train, cancer_val, cancer_test = split_list(cancer_images, train_ratio, val_ratio)
normal_train, normal_val, normal_test = split_list(normal_images, train_ratio, val_ratio)

# 📥 Kopyalama fonksiyonu
def copy_files(file_list, split_name, class_name):
    for src_path in file_list:
        fname = os.path.basename(src_path)
        dst_path = os.path.join(base_output_dir, split_name, class_name, fname)
        shutil.copy(src_path, dst_path)

# 🚚 Kopyala
copy_files(cancer_train, "train", "Cancer")
copy_files(cancer_val, "validation", "Cancer")
copy_files(cancer_test, "test", "Cancer")

copy_files(normal_train, "train", "Normal")
copy_files(normal_val, "validation", "Normal")
copy_files(normal_test, "test", "Normal")

print("Görüntüler başarıyla bölündü ve kopyalandı!")

