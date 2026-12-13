# notebooks/ — Teslim edilecek Jupyter Notebook

**Sorumlu:** Birleştirme A, içerik ortak · **Bitiş:** Pazar 18:00 (Restart & Run All testi dahil)

Teslim dosyası: `BIL458_Adaptif_Restorasyon.ipynb`
Kişisel deneme notebook'ları `notebooks/scratch/` altında tutulabilir (teslim edilmez).

## Kritik kural: "Restart & Run All" hatasız çalışmalı
Eğitim saatler sürdüğü için notebook'un ilk hücresinde şu bayraklar olacak:
```python
QUICK = True     # True: küçük alt küme (ör. 50 test örneği) + hazır checkpoint'ler
TRAIN = False    # True: modelleri sıfırdan eğit (saatler sürer)
SEEDS = [0, 1, 2]
```
- `QUICK=True` ile notebook **10–15 dakikada** baştan sona çalışmalı.
- Checkpoint'ler ve önceden hesaplanmış tam sonuç CSV'leri Drive'dan otomatik indirilir (link ilk hücrede).
- Tam sonuç tabloları önceden hesaplanmış CSV'lerden okunur, QUICK koşusu ise bunların küçük bir doğrulamasıdır.

## Kod notebook'un içinde mi olmalı?
Classroom'a yalnızca `.ipynb` yükleniyor. Değerlendiren kişinin repo olmadan çalıştırabilmesi için iki seçenek var:
1. **(Önerilen)** Pazar günü `src/` modüllerinin kodu notebook hücrelerine kopyalanır (`scripts/export_notebook.py` ile otomatik ya da elle).
2. Notebook'un ilk hücresi GitHub repo'sunu klonlar (repo herkese açık olmalı).

Raporda GitHub linki her durumda verilir.

## Bölümler (rapor sırasıyla aynı)
1. Kurulum, kütüphaneler, tohum sabitleme, bayraklar
2. Veri: DIV2K, ayrım, hasar sentezi örnekleri (4 tür × 3 şiddet)
3. Hasar segmentasyonu: model, (isteğe bağlı) eğitim, Dice/IoU tablosu, öğrenme eğrisi
4. Restorasyon: Telea, NS, PConv. Model ve (isteğe bağlı) eğitim, örnek çıktılar
5. Özellik çıkarımı ve seçiciler: etiketler, kural tabanlı, RF, özellik önemleri
6. Deneysel sonuçlar: sistem karşılaştırması, şiddete göre tablo, Wilcoxon, kalite–süre grafiği
7. Ablasyonlar: özellikler, kısmi evrişim, maske doğruluğu
8. Başarısızlık analizi
9. Birim testleri (`!pytest` ya da hücre içi `assert`'ler)
10. Mini demo: tek görüntüde uçtan uca akış

Her bölümün başında, neyin yapıldığını ve neden yapıldığını anlatan bir Markdown hücresi olmalı (kod düzeni ve yorum puanı için).

## Üretim ve doğrulama
```
python scripts/build_notebook.py --execute   # notebook'u yazar ve temiz kernel'de baştan sona çalıştırır (~95 s)
python scripts/make_quick_bundle.py          # quick_bundle.zip: 50 test örneği + tohum-0 checkpoint'leri (~70 MB)
```
- Notebook kodu `src/` modüllerinden çağırır; depo dışında açılırsa ilk hücre GitHub'dan klonlar (depo herkese açık).
- Veri/checkpoint yoksa `QUICK_BUNDLE_URL` (Drive linki) üzerinden `quick_bundle.zip` indirilir.
  Yalnızca bu paketle (tam veri olmadan) de baştan sona hatasız çalıştığı denendi.
- QUICK modda canlı doğrulamalar: segmentasyon Dice, özellikler ve benchmark metrikleri kayıtlı sonuçlarla
  karşılaştırılır (`assert`), seçiciler 3 tohumda yeniden eğitilir.

## Yapılacaklar
- [x] İskelet notebook (başlıklar ve bayraklar), Cuma
- [x] Bölümleri doldurma, Cumartesi akşam ve Pazar sabah
- [x] Drive linkleri ve otomatik indirme (`gdown`, temiz klasörde test edildi)
- [x] Temiz bir kernel'de "Restart & Run All" (Pazar 18:00)
