import os
import zipfile
import glob

print("1. Klasör oluşturuluyor: drive_content")
os.makedirs("drive_content", exist_ok=True)

target_dirs = [
    r"archive\chest_ct_scan",
    r"archive\iq_oth_nccd",
    r"archive\lung_colon_image_set",
    r"archive\lung_cancer_dataset_split",
    r"archive\lung_cancer_three_class_split"
]

zip_path = r"drive_content\datasets.zip"
print(f"\n2. ZIP dosyası oluşturuluyor: {zip_path}")
print("   * Bu işlem dosyaların boyutuna bağlı olarak 1-2 dakika sürebilir...")

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for t_dir in target_dirs:
        if os.path.exists(t_dir):
            print(f"   -> {t_dir} zip içerisine ekleniyor...")
            for root, dirs, files in os.walk(t_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, "archive") 
                    zipf.write(file_path, arcname)

print("   ✅ ZIP oluşturma tamamlandı!")

print("\n3. Colab yolları (path) Python dosyalarına ekleniyor...")
files = glob.glob('archive/**/*.py', recursive=True)
count = 0
for f in files:
    try:
        with open(f, 'r', encoding='utf-8') as file:
            content = file.read()
            
        if 'google.colab' in content: 
            continue
            
        replace_target = ""
        
        if 'chest_ct_scan' in f:
            win_path = r'r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\chest_ct_scan"'
            colab_path = '"/content/datasets/chest_ct_scan"'
            replace_target = f'base_dir = {win_path}'
        elif 'iq_oth_nccd' in f:
            win_path = r'r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\iq_oth_nccd"'
            colab_path = '"/content/datasets/iq_oth_nccd"'
            replace_target = f'base_dir = {win_path}'
        else:
            continue
            
        replacement = f"import sys\nif 'google.colab' in sys.modules:\n    base_dir = {colab_path}\nelse:\n    base_dir = {win_path}"
        
        if replace_target in content:
            new_content = content.replace(replace_target, replacement)
            with open(f, 'w', encoding='utf-8') as file:
                file.write(new_content)
            print(f"   -> Güncellendi: {f}")
            count += 1
    except Exception as e:
        print(f"   Hata {f}: {e}")

print(f"   ✅ Toplam {count} dosyaya Colab entegrasyonu eklendi.")
print("\nTüm işlemler başarıyla tamamlandı.")
