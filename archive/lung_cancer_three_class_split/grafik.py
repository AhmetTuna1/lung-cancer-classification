import os
import matplotlib.pyplot as plt

# Kendi dataset dizinini buraya yaz
base_path = r"C:\Users\oztas\Downloads\archive\lung_cancer_three_class_split"

splits = ['train', 'validation', 'test']
classes = ['lung_aca', 'lung_n', 'lung_scc']
class_labels = {'lung_aca': 'AdenoCA', 'lung_n': 'Normal', 'lung_scc': 'SCC'}

# Görüntü sayılarının toplanacağı yapı
split_counts = []
class_counts = []

# Renk paleti
colors_outer = ['#4B8BBE', '#FFD43B', '#306998']  # Train, Validation, Test renkleri
colors_inner = ['#A3CEF1', '#D2F5E3', '#F7C8E0'] * 3  # Her split için 3 sınıf

# Verileri oku
for split in splits:
    split_total = 0
    for cls in classes:
        folder = os.path.join(base_path, split, cls)
        count = len(os.listdir(folder)) if os.path.exists(folder) else 0
        class_counts.append(count)
        split_total += count
    split_counts.append(split_total)

# Grafik çizimi
fig, ax = plt.subplots(figsize=(9, 9))

# Dış çember (split bazlı)
wedges_outer, _ = ax.pie(
    split_counts,
    radius=1,
    labels=[f"{s.capitalize()} ({n})" for s, n in zip(splits, split_counts)],
    labeldistance=1.05,
    colors=colors_outer,
    wedgeprops=dict(width=0.3, edgecolor='w')
)

# İç çember (sınıf bazlı)
labels_inner = []
for i in range(3):  # Train, Validation, Test
    for j in range(3):  # lung_aca, lung_n, lung_scc
        idx = i * 3 + j
        cls_name = classes[j]
        count = class_counts[idx]
        labels_inner.append(f"{class_labels[cls_name]}: {count}")

wedges_inner, _ = ax.pie(
    class_counts,
    radius=0.7,
    labels=labels_inner,
    labeldistance=0.75,
    colors=colors_inner,
    wedgeprops=dict(width=0.3, edgecolor='w')
)

plt.setp(wedges_outer + wedges_inner, linewidth=1.5)
ax.set_title("Veri Seti Dağılımı: Train / Validation / Test & Sınıf Bazlı", fontsize=14)
plt.tight_layout()
plt.show()
