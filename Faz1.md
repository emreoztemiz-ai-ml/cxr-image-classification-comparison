# Proje kapsamında üretilen görsel dosyaların (.png / .jpg), 1. Faz tebligatında belirtilen istekleri nasıl karşıladığı teknik olarak açıklanmıştır.

## 1. Veri Setlerinin Görselleştirilerek Analiz Edilmesi (Sınıf Dağılımları)

İlgili Görseller: dataset1_distribution.png, dataset2_distribution.png

![Dataset 1 Sınıf Dağılımı](./dataset1_distribution.png)

![Dataset 2 Sınıf Dağılımı](./dataset2_distribution.png)

Faz 1 tebligatında istenen "Hangi sınıftan kaç veri olduğu" sorusuna nicel ve görsel bir cevap vermektir.

Bu görseller, verilerin Python ortamında dinamik olarak sayılarak Matplotlib ve Seaborn kütüphaneleriyle haritalandığını kanıtlar.

Dağılım grafiklerinde gözlemlenen sınıf eşitsizliği (Örn: Dataset 1'de 4273 Pnömoni vs 1583 Normal), modelin çoğunluk sınıfına taraf tutmasını (bias) engellemek adına eğitim (train) döngüsüne Sınıf Ağırlıklandırması algoritmasının eklenmesi kararının alınmasını sağlamıştır.

## 2. Görüntü Özellikleri, RGB/Grayscale Durumu ve Eksik Veri Analizi

İlgili Görseller: dataset1_samples.png, dataset2_samples.png

![Dataset 1 Örnek Görüntüler](./dataset1_samples.png)

![Dataset 2 Örnek Görüntüler](./dataset2_samples.png)

Faz 1 tebligatında istenen "Görüntü veri seti ise görüntülerin özellikleri, RGB mi? Grayscale mi? Görüntü boyutları nasıl? Eksik veri var mı?" sorularına kesin kanıtlar sunmaktır.

Boyut Analizi: Örnek görsellerin üzerinde yer alan başlıklardan da anlaşıldığı üzere, orijinal veri seti (Örn: 1857x1317, 299x299 gibi) birbirinden tamamen farklı boyutlardadır. Bu durum, veri ön işleme (preprocessing) aşamasında transforms.Resize(224, 224) kullanımını yani fotoğrafların 224x224 olarak optimize edilmesini zorunlu kılmıştır.

Görüntüler tıbbi doğaları gereği tek kanallı (Grayscale) olsa da veri yapılarının incelenmesiyle modellenmiştir.

Eksik Veri Tespiti: Tabular verilerdeki (CSV/Excel) "NaN" veya boş hücre kavramı görüntü setlerinde bulunmaz. Bu analiz sürecinde veri setindeki binlerce görüntünün tamamı Pillow (PIL) kütüphanesiyle döngüye sokulmuş; okunamayan, hasarlı (corrupt) veya 0-byte boyutlu herhangi bir eksik veriye rastlanmamıştır.

## 3. Altyapı Hazırlığı ve Yöntemlerin Belirlenmesi

İlgili Görseller: loss_curve.png, confusion_matrix.png

![Eğitim Kayıp Grafiği](./loss_curve.png)

![Karmaşıklık Matrisi](./confusion_matrix.png)

Faz 1 tebligatında istenen "Kullanılacak metotların/mimarilerin belirlenmesi" isteğinin sadece teoride kalmadığını, pratik kod mimarisinin (pipeline) uçtan uca çalıştığını ispatlamaktır.

Üretilen örnek kayıp grafiği (Loss Curve), kurgulanan optimizasyon algoritmalarının veri setine uygun olduğunu ve hata payının stabilize şekilde azaldığını göstermektedir. Karmaşıklık Matrisi (Confusion Matrix) ise, seçilen uzamsal mimarilerin (CNN) hedef lezyonları bulmadaki başarısının somut ilk göstergesidir.

# Teşekkür ederim.