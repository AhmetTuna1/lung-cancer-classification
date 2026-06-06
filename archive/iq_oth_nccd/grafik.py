"""
IQ-OTH/NCCD Lung Cancer Dataset - Veri Dagilimi Gorsellestirme
Train / Validation / Test icindeki Benign, Malignant ve Normal dagilimi
"""
import os
import matplotlib.pyplot as plt
import numpy as np

base_path = r"C:\Users\90534\OneDrive\Masaüstü\lung cancer\archive\iq_oth_nccd"

def count_images(base_path):
    data_splits = ['train', 'validation', 'test']
    classes = ['Benign', 'Malignant', 'Normal']
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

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
    classes = ['Benign', 'Malignant', 'Normal']

    bar_width = 0.25
    x = np.arange(len(splits))

    benign_counts = [counts[split]['Benign'] for split in splits]
    malignant_counts = [counts[split]['Malignant'] for split in splits]
    normal_counts = [counts[split]['Normal'] for split in splits]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - bar_width, benign_counts, width=bar_width, label='İyi Huylu (Benign)', color='#66ccff')
    bars2 = ax.bar(x, malignant_counts, width=bar_width, label='Kötü Huylu (Malignant)', color='#ff6666')
    bars3 = ax.bar(x + bar_width, normal_counts, width=bar_width, label='Normal', color='#66cc66')

    # Her bar uzerine degerleri yaz
    for bar in list(bars1) + list(bars2) + list(bars3):
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Veri Bolumu')
    ax.set_ylabel('Goruntu Sayisi')
    ax.set_title('IQ-OTH/NCCD Dataset - Train / Validation / Test Dagilimi')
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend()
    plt.tight_layout()
    plt.show()

counts = count_images(base_path)
plot_bar_chart(counts)
