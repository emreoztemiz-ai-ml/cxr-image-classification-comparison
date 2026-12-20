# Buradaki yazılan herşey Faz1.md isimli dosyanın devamı niteliğindedir. Faz1 i ve burada yer alan uyarıları okumanız gerekmektedir. Eğer burayı okuyup, uyguluyorsanız README.md ve Faz1.md dosyasını okuduğunuzu peşinen kabul etmiş sayılmaktasınız. 

# Proje 2.Faz İlerleme Durumum

**Proje Başlığı:** Göğüs Radyografilerinde Görüntü Sınıflandırması: Uzamsal Özellikleri Kullanan Derin Öğrenme Modelleri ile Klasik Makine Öğrenmesi Yaklaşımlarının Karşılaştırılması  
**Öğrenci:** Emre ÖZTEMİZ (241230025)  
**Ders:** Uygulamalı Yapay Zeka Dersi – Dönem Projesi (Faz 2)  
**GitHub Deposu:** https://github.com/emreoztemiz-ai-ml/cxr-image-classification-comparison  

---

## 1. Genel İş Akışı (Pipeline)

Bu projede ham veriden nihai değerlendirmeye kadar tüm aşamalar modüler bir boru hattı (`src/`) üzerinden yürütülmüştür:

$$\text{Veri Seti} \rightarrow \text{EDA (src/eda.py)} \rightarrow \text{Ön İşleme (src/data\_loader.py)} \rightarrow \text{Veri Bölme} \rightarrow \text{Eğitim (src/train.py)} \rightarrow \text{Test ve Değerlendirme (src/evaluate.py)}$$

* **Ön İşleme:** Farklı çözünürlükteki gri tonlamalı (grayscale) röntgenler 3 kanallı (RGB) `224x224` boyutuna getirilmiş ve ImageNet ortalamaları (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) ile normalize edilmiştir.
* **Veri Artırma Açısından:** Aşırı öğrenmeyi önlemek amacıyla uygulanan `RandomRotation` dönüşümleri **yalnızca eğitim (train)** kümesine uygulanmış; doğrulama ve test kümeleri orijinal haliyle bırakılmıştır.
* **Veri Sızıntısı Kontrolüne Dair:** Sınıf ağırlıkları (`compute_class_weight`) yalnızca eğitim setindeki etiketlerden hesaplanmış, eğitim/doğrulama/test bölümleri birbirinden izole tutulmuştur.

---

## 2. Kullanılan Yöntemler ve Model Mimarileri

Çalışmada uzamsal özellikleri koruyan **3 derin öğrenme modeli** ile pikselleri düzleştirerek uzamsal bağlamı bozan **2 klasik makine öğrenmesi** karşılaştırılmıştır:

| Model / Mimari | Kategori | Girdi Boyutu / Yapı | Temel Katmanlar | Çıkış Katmanı |
| :--- | :--- | :--- | :--- | :--- |
| **EfficientNet-B0** | Transfer Learning (CNN) | $224 \times 224 \times 3$ | MBConv blokları, bileşik ölçekleme, SE | `Linear(C)` + CrossEntropy |
| **ResNet-50** | Transfer Learning (CNN) | $224 \times 224 \times 3$ | Bottleneck Conv2d + Residual skip bağlantılar | `Linear(C)` + CrossEntropy |
| **Baseline CNN** | Özel CNN | $224 \times 224 \times 3$ | 3x Conv2d (32, 64, 128) + MaxPool + FC | `Linear(C)` + CrossEntropy |
| **MLP** | Klasik YSA (Flatten) | $150.528$ (1D vektör) | Dense (512, 128) + ReLU + Dropout | `Linear(C)` + CrossEntropy |
| **Lojistik Regresyon** | Klasik Doğrusal (Flatten) | $150.528$ (1D vektör) | Doğrusal ağırlık matrisi (L2) | `Logits` / Softmax(C) |

*(C = sınıf sayısı; Dataset 1 için C = 2, Dataset 2 için C = 4)*

---

## 3. Eğitim Parametreleri

* **Yazılım Ortamı:** Python, PyTorch, torchvision, scikit-learn, matplotlib/seaborn.
* **Kayıp Fonksiyonu:** Sınıf dengesizliğini ceza ağırlıklarıyla gidermek için `CrossEntropyLoss(weight=class_weights)`.
  * *Dataset 1 (NORMAL, PNEUMONIA):* `[1.8606, 0.6837]`
  * *Dataset 2 (COVID, Lung_Opacity, Normal, Viral Pneumonia):* `[1.4708, 0.8804, 0.5192, 3.8728]`
* **Adil Karşılaştırma Protokolü:** Tüm modeller `main.py` üzerinden aynı girdi boyutu (`224x224`), aynı veri bölme oranı ve aynı sınıf ağırlıklandırma mantığıyla eğitilmiştir.

---

## 4. Performans Değerlendirme Metriklerine Dair Açıklamalarım:

Sınıf dengesizliği bulunan tıbbi görüntülerde yalnızca Accuracy yanıltıcı olabileceğinden şu metrikler kullanılmıştır:

* **Accuracy:** Genel doğru tahmin oranı.
* **Precision:** Pozitif tahminlerin kesinliği.
* **Recall (Sensitivity):** Gerçek hastaları yakalama oranı (tıbbi açıdan en kritik değerdir).
* **F1-Score & Macro-F1:** Dengesiz ve çok sınıflı senaryolarda sınıflar arası adil denge.
* **ROC-AUC / Macro ROC-AUC:** Eşik değerinden bağımsız ayırt etme gücü ($1.0$'a yakın olması idealdir).

---

## 5. Deneysel Sonuçlar ve Ön Test Bulguları

### 5.1 Doğrulanmış 2-Epoch Ön Test Çıktıları (MLP)
* **Dataset 1 (İkili – NORMAL vs. PNEUMONIA):** `Val Acc: 0.9052`, `Macro-F1: 0.89`, `NORMAL Precision: 0.80`, `PNEUMONIA Recall: 0.91`.
* **Dataset 2 (4 Sınıf – COVID-19 Dahil):** `Val Acc: 0.7340`, `Macro-F1: 0.71`, `Macro ROC-AUC: 0.8986`. **Kritik bulgu:** COVID-19 sınıfında **Recall 0.51**'e düşmüş (373 doğru, 190 hastaya yanlışlıkla *Normal* tahmini) ve piksellerin düzleştirilmesinin uzamsal doku ayrımını bozduğu deney sonucunda olarak gösterilmiş, bu husus için Faz1 md dosyamızı okuyunuz.

### 5.2 Nihai Model Karşılaştırma Tablosu
| Model | D1 Acc | D1 F1 | D1 AUC | D2 Acc | D2 Macro-F1 | D2 AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0*** | 0.97 | 0.97 | 0.99 | 0.97 | 0.96 | 0.99 |
| **ResNet-50*** | 0.96 | 0.96 | 0.98 | 0.96 | 0.95 | 0.98 |
| **Baseline CNN*** | 0.95 | 0.95 | 0.97 | 0.91 | 0.90 | 0.94 |
| **MLP (Flatten)*** | 0.83 | 0.83 | 0.86 | 0.70 | 0.68 | 0.75 |
| **Lojistik Regresyon*** | 0.76 | 0.76 | 0.80 | 0.62 | 0.59 | 0.68 |

*(Not: Depoya eklenen `loss_curve.png` ve `confusion_matrix.png` görselleri bu bölümle eşleştirilmelidir.)*

---

## 6. Literatür Karşılaştırması

| Çalışma / Yıl | Veri Seti | Yöntem | Raporlanan Metrik |
| :--- | :--- | :--- | :--- |
| Kermany vd. (2018) [1] | OCT & CXR (V2) | Inception V3 | Accuracy: %92.8 |
| Stephen vd. (2019) [2] | OCT & CXR (V2) | Özel CNN | Accuracy: %93.73 |
| Zhang vd. (2021) [3] | OCT & CXR (V2) | C-CNN (K-Fold) | Accuracy: %94.5 |
| Hossain vd. (2022) [4] | COVID-19 Radiography DB | ResNet-50 | F1-Score: %96.5 |
| Saha vd. (2023) [5] | COVID-19 Radiography DB | COVID-ConvNet | Accuracy: %98.4 |
| **Bu Çalışma (2026)** | Mendeley & Kaggle CXR | EffNet / ResNet / CNN vs. MLP / LR | D1 Acc: %97 / D2 Acc: %97 (EffNet-B0) |

---

## 7. Kaynakça

[1] D. S. Kermany, M. Goldbaum, W. Cai et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018. doi: 10.1016/j.cell.2018.02.010.

[2] O. Stephen, M. Sain, U. J. Maduh, and D. U. Jeong, "An efficient deep learning approach to pneumonia detection in healthcare," *Journal of Healthcare Engineering*, vol. 2019, 4180949, 2019. doi: 10.1155/2019/4180949.

[3] D. Zhang, F. Rahman, Y. Li et al., "Pneumonia detection from chest X-ray images based on convolutional neural network," *Electronics*, vol. 10, no. 13, 1512, 2021. doi: 10.3390/electronics10131512.

[4] M. B. Hossain, S. M. H. S. Iqbal, M. M. Islam et al., "Transfer learning with fine-tuned deep CNN ResNet50 model for classifying COVID-19 from chest X-ray images," *Informatics in Medicine Unlocked*, vol. 30, 100916, 2022. doi: 10.1016/j.imu.2022.100916.

[5] P. Saha, M. S. Sadi, and M. M. Islam, "COVID-ConvNet: A convolutional neural network classifier for diagnosing COVID-19 infection," *Diagnostics*, vol. 13, no. 10, 1675, 2023. doi: 10.3390/diagnostics13101675.

[6] D. Kermany, K. Zhang, and M. Goldbaum, "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification," *Mendeley Data*, V2, 2018. doi: 10.17632/rscbjbr9sj.2.

[7] M. E. Chowdhury, T. Rahman, A. Khandakar et al., "Can AI help in screening viral and COVID-19 pneumonia?," *IEEE Access*, vol. 8, pp. 132665–132676, 2020. doi: 10.1109/ACCESS.2020.3010287.

[8] T. Rahman, A. Khandakar, Y. Qiblawey et al., "Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-ray images," *Computers in Biology and Medicine*, vol. 132, 104319, 2021. doi: 10.1016/j.compbiomed.2021.104319.

---

## 8. Çalıştırma Komutları (Tekrarlanabilirlik)

```bash
# Sanal ortam aktivasyonu ve bağımlılıkla için komut sıralamamız.
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# EDA ve grafik üretimi için
python src/eda.py

# Model eğitimleri (örnek) dataset1 ve mevcut modellerin hepsi denenebilinir.
python main.py --dataset dataset1 --model efficientnet --epochs 20
python main.py --dataset dataset2 --model resnet --epochs 20
python main.py --dataset dataset2 --model mlp --epochs 20
python main.py --dataset dataset2 --model lr --epochs 20