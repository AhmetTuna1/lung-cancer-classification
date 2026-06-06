import os
import glob

print("Colab yollari (path) Python dosyalarina ekleniyor...")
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
            print(f" -> Guncellendi: {f}")
            count += 1
    except Exception as e:
        print(f" Hata {f}: {e}")

print(f" Toplam {count} dosyaya Colab entegrasyonu eklendi.")
print("Tum islemler basariyla tamamlandi.")
