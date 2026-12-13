# tests/ — Birim testleri

**Sorumlu:** Her kişi kendi modülünün testini yazar. Raporun **Test Süreçleri ve Etik** bölümünde (A yazar)
bu testler listelenir.

Çalıştırma: `pytest tests/ -q`

| Dosya | Sorumlu | Neyi test eder |
|---|---|---|
| `test_utils.py` | Ortak | Aynı tohumla aynı rastgele sayılar; I/O'da RGB/BGR karışmıyor |
| `test_damage.py` | A | Maske değerleri {0..4}; alan oranı şiddet aralığında; aynı tohum aynı hasar; maskesiz pikseller temiz görüntüyle aynı |
| `test_split.py` | A | **Veri sızıntısı yok:** train/val/test kaynak kümeleri kesişmiyor |
| `test_segmentation.py` | A | Çıktı şekli; Dice(boş, boş) tanımlı; mükemmel tahminde Dice = 1 |
| `test_features.py` | A | 3 px çizgide genişlik ≈ 3; kare için solidity ≈ 1; boş maskede NaN yok |
| `test_selector.py` | A | Etiket kuralı küçük bir örnekte doğru; `predict` geçerli yöntem adı döndürüyor |
| `test_inpainting.py` | B | Tamamen geçerli maskede PartialConv2d = Conv2d; maske güncellemesi doğru; çıktıda sağlam pikseller değişmiyor |
| `test_metrics.py` | B | Aynı görüntüde MAE = 0, SSIM = 1; maskeli MAE yalnızca maske içinde hesaplanıyor |

## Yapılacaklar
- [x] Testleri modüllerle birlikte yazma (sona bırakmayın)
- [x] Pazar: `pytest` çıktısı → `report/pytest_output.txt` (102 test, rapora alıntı/ekran görüntüsü)
