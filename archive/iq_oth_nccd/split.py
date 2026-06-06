"""
IQ-OTH/NCCD Lung Cancer Dataset - Veri Bolme Scripti
Siniflar: Benign, Malignant, Normal
Oran: %80 Train / %10 Validation / %10 Test
"""
import os
import shutil
import random

# Orijinal veri seti yolu
raw_data_dir = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\iq_oth_nccd_raw\The IQ-OTHNCCD lung cancer dataset"

# Cikis dizini
base_output_dir = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\iq_oth_nccd"

# Bolme oranlari
train_ratio = 0.80
val_ratio   = 0.10
test_ratio  = 0.10

# Sinif eslestirmesi (orijinal klasor adi -> hedef klasor adi)
class_mapping = {
    "Bengin cases": "Benign",
    "Malignant cases": "Malignant",
    "Normal cases": "Normal"
}

# Klasorleri olustur
splits = ["train", "validation", "test"]
for split in splits:
    for cls in class_mapping.values():
        path = os.path.join(base_output_dir, split, cls)
        os.makedirs(path, exist_ok=True)

# Bolme fonksiyonu
def split_list(file_list, train_ratio, val_ratio):
    total = len(file_list)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return file_list[:train_end], file_list[train_end:val_end], file_list[val_end:]

# Kopyalama fonksiyonu
def copy_files(file_list, split_name, class_name):
    dst_dir = os.path.join(base_output_dir, split_name, class_name)
    for src_path in file_list:
        fname = os.path.basename(src_path)
        dst_path = os.path.join(dst_dir, fname)
        counter = 1
        while os.path.exists(dst_path):
            name, ext = os.path.splitext(fname)
            dst_path = os.path.join(dst_dir, f"{name}_{counter}{ext}")
            counter += 1
        shutil.copy2(src_path, dst_path)

random.seed(42)

# Her sinif icin islem yap
print("Veri seti boluyor...\n")
all_stats = {}

for orig_name, target_name in class_mapping.items():
    class_path = os.path.join(raw_data_dir, orig_name)
    if not os.path.exists(class_path):
        print(f"UYARI: {class_path} bulunamadi!")
        continue
    
    # Tum goruntuler (alt klasorlerde de olabilir)
    images = []
    for root, dirs, files in os.walk(class_path):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                images.append(os.path.join(root, f))
    
    random.shuffle(images)
    train_files, val_files, test_files = split_list(images, train_ratio, val_ratio)
    
    copy_files(train_files, "train", target_name)
    copy_files(val_files, "validation", target_name)
    copy_files(test_files, "test", target_name)
    
    all_stats[target_name] = {
        "train": len(train_files),
        "validation": len(val_files),
        "test": len(test_files),
        "total": len(images)
    }
    print(f"  {target_name}: {len(images)} goruntu -> Train:{len(train_files)} Val:{len(val_files)} Test:{len(test_files)}")

print(f"\n{'Split':<15}", end="")
for cls in class_mapping.values():
    print(f" {cls:>10}", end="")
print(f" {'Toplam':>10}")
print("-" * 55)

for split in splits:
    print(f"{split:<15}", end="")
    total = 0
    for cls in class_mapping.values():
        count = all_stats.get(cls, {}).get(split, 0)
        total += count
        print(f" {count:>10}", end="")
    print(f" {total:>10}")

print("-" * 55)
print(f"{'TOPLAM':<15}", end="")
grand_total = 0
for cls in class_mapping.values():
    t = all_stats.get(cls, {}).get("total", 0)
    grand_total += t
    print(f" {t:>10}", end="")
print(f" {grand_total:>10}")

print("\nVeri seti basariyla bolundu!")
