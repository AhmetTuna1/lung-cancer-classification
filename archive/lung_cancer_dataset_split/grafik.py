import os
import matplotlib.pyplot as plt
import numpy as np

def count_images(base_path):
    data_splits = ['train', 'test', 'validation']
    classes = ['Cancer', 'Normal']
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')

    counts = {split: {cls: 0 for cls in classes} for split in data_splits}

    for split in data_splits:
        for cls in classes:
            class_path = os.path.join(base_path, split, cls)
            if os.path.exists(class_path):
                total = sum(1 for f in os.listdir(class_path) if f.lower().endswith(image_extensions))
                counts[split][cls] = total
    return counts

def plot_bar_chart(counts):
    splits = list(counts.keys())
    classes = ['Cancer', 'Normal']

    bar_width = 0.35
    x = np.arange(len(splits))

    cancer_counts = [counts[split]['Cancer'] for split in splits]
    normal_counts = [counts[split]['Normal'] for split in splits]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - bar_width/2, cancer_counts, width=bar_width, label='Cancer', color='#ff6666')
    bars2 = ax.bar(x + bar_width/2, normal_counts, width=bar_width, label='Normal', color='#66cc66')

    # Her bar üzerine değerleri yaz
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3pt yukarıya
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Veri Bölümü')
    ax.set_ylabel('Görüntü Sayısı')
    ax.set_title('Train / Test / Validation Görüntü Dağılımı (Cancer vs Normal)')
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend()
    plt.tight_layout()
    plt.show()

# 📂 Klasör yolu
base_path = r"C:\Users\oztas\Downloads\archive\lung_cancer_dataset_split"

# ✅ Veri sayısı topla ve çubuk grafik çiz
counts = count_images(base_path)
plot_bar_chart(counts)
