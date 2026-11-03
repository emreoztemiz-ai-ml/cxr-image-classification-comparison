import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import numpy as np

def analyze_and_visualize(dataset_dir, dataset_name):
    if not os.path.exists(dataset_dir):
        print(f"Uyarı: {dataset_dir} bulunamadı!")
        return

    classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    class_counts = {}
    sample_images = {}
    image_specs = {}

    print(f"\n[{dataset_name.upper()}] Analizi Başlıyor...")

    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        images = [img for img in os.listdir(cls_dir) if img.endswith(('.png', '.jpg', '.jpeg'))]
        class_counts[cls] = len(images)
        
        if len(images) > 0:
            sample_img_path = os.path.join(cls_dir, images[0])
            img = Image.open(sample_img_path)
            sample_images[cls] = img
            img_arr = np.array(img)
            
            # Görüntü özelliklerini çıkarma 
            channels = 1 if len(img_arr.shape) == 2 else img_arr.shape[2]
            color_mode = "Grayscale (1 Kanal)" if channels == 1 else "RGB (3 Kanal)"
            image_specs[cls] = f"Boyut: {img.size[0]}x{img.size[1]} | Format: {color_mode}"

    # 1. Sınıf Dağılımı Grafiği (Bar Chart)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(class_counts.keys()), y=list(class_counts.values()), palette="viridis")
    plt.title(f'{dataset_name.upper()} - Sınıf Dağılımı (Toplam: {sum(class_counts.values())} Görüntü)')
    plt.ylabel('Görüntü Sayısı')
    plt.xlabel('Sınıflar')
    for i, v in enumerate(class_counts.values()):
        plt.text(i, v + (max(class_counts.values())*0.02), str(v), ha='center', fontweight='bold')
    plt.savefig(f'{dataset_name}_distribution.png')
    plt.close()

    # 2. Örnek Görüntüler ve Özellikler Grid'i
    fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 5))
    if len(classes) == 1: axes = [axes]
    
    for ax, cls in zip(axes, classes):
        ax.imshow(sample_images[cls], cmap='gray')
        ax.set_title(f"{cls}\n{image_specs[cls]}", fontsize=10)
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(f'{dataset_name}_samples.png')
    plt.close()
    
    print(f"{dataset_name} için Sınıf Dağılımı:")
    for c, count in class_counts.items():
        print(f" - {c}: {count} adet ({image_specs[c]})")
    print(f"-> Grafikler '{dataset_name}_distribution.png' ve '{dataset_name}_samples.png' olarak kaydedildi.")

if __name__ == "__main__":
    analyze_and_visualize(os.path.join(".", "data", "dataset1"), "dataset1")
    analyze_and_visualize(os.path.join(".", "data", "dataset2"), "dataset2")