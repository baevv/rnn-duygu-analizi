# RNN ile Film Yorumu Duygu Analizi

IMDB film yorumlarının **olumlu / olumsuz** olduğunu tahmin eden üç tekrarlayan sinir ağı modelinin karşılaştırması:

- **SimpleRNN** (temel model)
- **LSTM**
- **GRU**

Üç model de aynı yapıdadır, sadece RNN katmanı değişir:

```
Embedding(10000 → 64) → SimpleRNN / LSTM / GRU (64) → Dropout(0.3) → Dense(1, sigmoid)
```

## Veri seti

[IMDB Movie Reviews](https://ai.stanford.edu/~amaas/data/sentiment/): 50.000 İngilizce yorum (25.000 eğitim + 25.000 test), dengeli etiketler.
Keras üzerinden ilk çalıştırmada otomatik indirilir (~17 MB), elle bir şey indirmene gerek yok.

## Kurulum (VS Code)

1. Python 3.10–3.12 kurulu olsun.
2. Repoyu klonla ve klasörü VS Code'da aç.
3. Terminalde sanal ortam oluştur ve paketleri kur:

   ```bash
   python -m venv .venv
   ```

   Windows:
   ```bash
   .venv\Scripts\activate
   ```

   macOS / Linux:
   ```bash
   source .venv/bin/activate
   ```

   ```bash
   pip install -r requirements.txt
   ```

4. VS Code'da **Python** ve **Jupyter** eklentilerini kur.
5. `duygu_analizi.ipynb` dosyasını aç, sağ üstten çekirdek (kernel) olarak `.venv` ortamını seç ve **Run All** de.

GPU gerekmez. Sıradan bir dizüstü bilgisayarda tüm notebook birkaç dakikada çalışır.

## Notebook içeriği

1. Kütüphaneler ve sabit rastgelelik tohumu
2. Hiperparametreler
3. Veriyi yükleme, sayıları kelimeye geri çevirme, uzunluk dağılımı
4. Padding ile dizileri eşit uzunluğa getirme
5. Model tanımları: katman tablosu (çıkış şekli, aktivasyon, parametre), `model.summary()`, mimari diyagramı, parametre formülleri
6. Eğitim (EarlyStopping ile)
7. Sonuç tablosu, eğitim grafikleri, en iyi epoch / durma noktası, doğruluk/süre karşılaştırması
8. Karmaşıklık matrisleri, precision / recall / F1
9. Hata analizi: modelin en emin olduğu halde yanıldığı yorumlar
10. Kendi cümlelerinle tahmin
11. Modelleri kaydetme (`modeller/`, git'e eklenmez)
12. Değerlendirme

## Çıktılar

Notebook çalışınca `sonuclar/` klasörüne şunlar kaydedilir:

| Dosya | İçerik |
|---|---|
| `mimari.png` | Üç modelin katman diyagramı (çıkış şekilleri ve parametre sayılarıyla) |
| `egitim_grafikleri.png` | Epoch başına eğitim / doğrulama doğruluğu ve kaybı (üç model birlikte) |
| `epoch_detay.png` | Her model ayrı panelde: en iyi epoch, durma noktası ve ezberleme bölgesi |
| `karsilastirma.png` | Test doğruluğu ve eğitim süresi çubuk grafiği |
| `karmasiklik_matrisleri.png` | Her model için karmaşıklık matrisi |
| `sonuclar.csv` | Tüm metrikler (doğruluk, precision, recall, F1, süre, parametre) |

## Örnek sonuçlar

Test ortamında (CPU) alınan sonuçlar. Senin bilgisayarında küçük farklar olabilir:

| Model     | Doğruluk | Precision | Recall | F1    | Süre  |
|-----------|---------:|----------:|-------:|------:|------:|
| SimpleRNN | 0.835    | 0.841     | 0.826  | 0.833 | 26 sn |
| LSTM      | 0.870    | 0.877     | 0.862  | 0.869 | 51 sn |
| GRU       | 0.851    | 0.847     | 0.858  | 0.852 | 38 sn |
