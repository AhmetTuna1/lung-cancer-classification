import os, hashlib
from PIL import Image

def image_md5(path):
    with Image.open(path).resize((128,128)) as im:  # küçük boyuta indirerek hız kazanır
        data = im.tobytes()
    return hashlib.md5(data).hexdigest()

def collect_hashes(dir_path):
    hashes = {}
    for root, _, files in os.walk(dir_path):
        for f in files:
            full = os.path.join(root, f)
            h = image_md5(full)
            hashes.setdefault(h, []).append(full)
    return hashes

train_hashes = collect_hashes(r"C:\...\train")
test_hashes  = collect_hashes(r"C:\...\test")

# Aynı hash değeri hem train hem test’te var mı?
dupes = []
for h, files in test_hashes.items():
    if h in train_hashes:
        dupes.extend(train_hashes[h] + files)

if dupes:
    print("UYARI! Aşağıdaki dosyalar neredeyse birebir aynı görüntüler:", *dupes, sep="\n")
else:
    print("Görüntü tabanlı da çakışma yok.")
 