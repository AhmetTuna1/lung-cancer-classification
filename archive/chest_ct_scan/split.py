"""
Chest CT-Scan Images Dataset - Veri Bölme Scripti
Orijinal 4 sınıfı (adenocarcinoma, large cell carcinoma, squamous cell carcinoma, normal)
ikili sınıflandırmaya (Cancer vs Normal) dönüştürür.
Oran: %80 Train / %10 Validation / %10 Test
"""
import os
import shutil
import random

# 📁 Orijinal veri seti yolu (Kaggle'dan indirilen ham veri)
raw_data_dir = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\chest_ct_scan_raw\Data"

# 📁 Çıkış dizini
base_output_dir = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\chest_ct_scan"

# 📊 Bölme oranları
train_ratio = 0.80
val_ratio   = 0.10
test_ratio  = 0.10

# 📁 Klasörleri oluştur
splits = ["train", "validation", "test"]
classes = ["Cancer", "Normal"]

for split in splits:
    for cls in classes:
        path = os.path.join(base_output_dir, split, cls)
        os.makedirs(path, exist_ok=True)

# 📜 Tüm split'lerden görüntüleri topla
cancer_images = []
normal_images = []

for split_name in ["train", "test", "valid"]:
    split_path = os.path.join(raw_data_dir, split_name)
    if not os.path.exists(split_path):
        continue
    for class_folder in os.listdir(split_path):
        class_path = os.path.join(split_path, class_folder)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                full_path = os.path.join(class_path, fname)
                if 'normal' in class_folder.lower():
                    normal_images.append(full_path)
                else:
                    cancer_images.append(full_path)

print(f"Toplam Cancer görüntüsü: {len(cancer_images)}")
print(f"Toplam Normal görüntüsü: {len(normal_images)}")

# 🔀 Karıştır
random.seed(42)
random.shuffle(cancer_images)
random.shuffle(normal_images)

# 📊 Bölme fonksiyonu
def split_list(file_list, train_ratio, val_ratio):
    total = len(file_list)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return file_list[:train_end], file_list[train_end:val_end], file_list[val_end:]

cancer_train, cancer_val, cancer_test = split_list(cancer_images, train_ratio, val_ratio)
normal_train, normal_val, normal_test = split_list(normal_images, train_ratio, val_ratio)

# 📥 Kopyalama fonksiyonu
def copy_files(file_list, split_name, class_name):
    dst_dir = os.path.join(base_output_dir, split_name, class_name)
    for src_path in file_list:
        fname = os.path.basename(src_path)
        # Dosya adı çakışmalarını önle
        dst_path = os.path.join(dst_dir, fname)
        counter = 1
        while os.path.exists(dst_path):
            name, ext = os.path.splitext(fname)
            dst_path = os.path.join(dst_dir, f"{name}_{counter}{ext}")
            counter += 1
        shutil.copy2(src_path, dst_path)

# 🚚 Kopyala
print("\nKopyalama başlıyor...")
copy_files(cancer_train, "train", "Cancer")
copy_files(cancer_val, "validation", "Cancer")
copy_files(cancer_test, "test", "Cancer")

copy_files(normal_train, "train", "Normal")
copy_files(normal_val, "validation", "Normal")
copy_files(normal_test, "test", "Normal")

# 📊 Sonuç raporu
print("\nVeri seti basariyla bolundu!")
print(f"\n{'Split':<15} {'Cancer':>8} {'Normal':>8} {'Toplam':>8}")
print("-" * 45)
for split_name, (c, n) in zip(splits, 
    [(cancer_train, normal_train), (cancer_val, normal_val), (cancer_test, normal_test)]):
    print(f"{split_name:<15} {len(c):>8} {len(n):>8} {len(c)+len(n):>8}")
print("-" * 45)
print(f"{'TOPLAM':<15} {len(cancer_images):>8} {len(normal_images):>8} {len(cancer_images)+len(normal_images):>8}")
