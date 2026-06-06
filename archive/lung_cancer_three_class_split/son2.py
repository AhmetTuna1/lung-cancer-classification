import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array, save_img, ImageDataGenerator

# 🔧 Giriş ve çıkış klasörleri
input_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_split\train"
output_dir = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_augmented\train"

# 🎯 Hedef boyut ve çoğaltma sayısı
target_size = (224, 224)
augment_count = 5  # Her görselden kaç tane üretilecek

# 🔄 ImageDataGenerator: augment ve normalize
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

# 🧪 Sınıflar (örnek: lung_n, lung_aca, lung_scc)
for class_name in os.listdir(input_dir):
    input_class_path = os.path.join(input_dir, class_name)
    output_class_path = os.path.join(output_dir, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    if not os.path.isdir(input_class_path):
        continue

    for filename in os.listdir(input_class_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(input_class_path, filename)
            img = load_img(img_path, target_size=target_size)
            img_array = img_to_array(img).reshape((1,) + target_size + (3,))  # reshape for flow

            # 🔁 Augment işlemi
            counter = 0
            for batch in augmentor.flow(img_array, batch_size=1,
                                         save_to_dir=output_class_path,
                                         save_prefix='aug',
                                         save_format='jpg'):
                counter += 1
                if counter >= augment_count:
                    break

    print(f" {class_name} sınıfı için augment işlemi tamamlandı.")

print("\n🎉 Tüm sınıflar augment edildi. Klasör: lung_cancer_three_class_augmented/train/")
