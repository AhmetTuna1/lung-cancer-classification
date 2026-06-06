import os
import matplotlib.pyplot as plt

# Klasör yolu
base_path = r"C:\Users\oztas\Downloads\archive\lung_colon_image_set\lung_image_sets"
classes = ['lung_aca', 'lung_n', 'lung_scc']
class_labels = {'lung_aca': 'AdenoCA', 'lung_n': 'Normal', 'lung_scc': 'SCC'}

# Görüntü sayısı toplanıyor
class_counts = []
for cls in classes:
    folder = os.path.join(base_path, cls)
    count = len(os.listdir(folder)) if os.path.exists(folder) else 0
    class_counts.append(count)

# Renk paleti
colors = ['#A3CEF1', '#D2F5E3', '#F7C8E0']
labels = [f"{class_labels[cls]}: {count}" for cls, count in zip(classes, class_counts)]

# Grafik çizimi
fig, ax = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax.pie(
    class_counts,
    labels=labels,
    colors=colors,
    startangle=90,
    wedgeprops=dict(width=0.5, edgecolor='w'),
    autopct='%1.1f%%'
)
ax.set_title("Veri Seti Dağılımı (lung_image_sets)", fontsize=14)
plt.tight_layout()
plt.show()
