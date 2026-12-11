# src/damage/ — Sentetik hasar üretimi ve veri ayrımı

**Sorumlu:** Kişi A · **Bitiş:** Cuma ~20:00 (B'nin PConv eğitimi buna bağlı, ilk iş bu)

## Amaç
DIV2K'daki temiz görüntülerden **hasarlı görüntü + piksel düzeyinde sınıf maskesi + meta bilgi**
üretmek. Maske, hasarın eklendiği yerden otomatik çıkar, yani etiketleme gerekmez.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `synth.py` | `synthesize_damage(...)` ve her hasar türü için ayrı fonksiyon |
| `split.py` | DIV2K → train/val/test ayrımı (kaynak görüntü listesi JSON olarak) |
| `dataset.py` | PyTorch `Dataset` sınıfları: `OnTheFlyDamageDataset` (train, her epoch yeni hasar) ve `FixedDamageDataset` (val/test, diskten okur) |

## Hasar türleri
| Sınıf | Tür | Nasıl üretilir |
|---|---|---|
| 1 | **Çizik** | 1–5 px kalınlıkta rastgele kübik Bezier eğrileri. Açık/beyaz renk, kenarlarda hafif blur. |
| 2 | **Yırtık** | Kenarı tırtıklı (rastgele yürüyüş), geniş ve düzensiz bant. Kâğıt rengiyle (krem/beyaz) doldurulur. |
| 3 | **Leke** | Gauss blob veya Perlin gürültüsünden düzensiz şekil. Kahverengi/sarı ton, **alfa 0.5–0.9** ile karıştırılır. |
| 4 | **Eksik bölge** | Düzensiz poligon veya fırça darbesi delikleri. Siyah/beyaz/gri dolgu. |

## Şiddet
Toplam hasarlı alan oranına göre belirlenir (`configs/default.yaml`):
düşük %1–5 · orta %5–15 · yüksek %15–30. Üretici, hedef aralığa girene kadar hasar ekler.

## Gerçekçilik (segmentasyon kolay olmasın)
- Hasar renklerinde gürültü ve küçük renk sapması
- Kenarlarda 1–2 px blur
- Bazı örneklerde global "eski fotoğraf" efekti: sepya, kontrast düşürme, film grenı.
  **GT temiz kalır.** Bu efekt hem girdiye hem GT'ye uygulanırsa hasar sayılmaz. Hangisinin seçildiği raporda belirtilmeli.
- Türler üst üste binebilir. Çakışan pikselde son eklenen türün sınıfı yazılır.

## Veri ayrımı (sızıntı önleme)
- `DIV2K_train_HR` 0001–0800 → tohumlu karıştırma → 700 **train**, 100 **val**
- `DIV2K_valid_HR` 0801–0900 → **test**
- Ayrım **kaynak görüntüye** göre yapılır. Aynı fotoğraftan çıkan patch'ler hep aynı kümede kalır.
- Liste `data/splits.json` dosyasına yazılır ve git'e eklenir.

## Meta (`meta.json`)
```json
{"source_id": "0812", "split": "test", "variant": 3, "types": ["scratch", "stain"],
 "severity": "medium", "area_ratio": 0.087, "crop_xy": [412, 980], "seed": 1234}
```

## Yapılacaklar
- [ ] `split.py` + `data/splits.json`
- [ ] Dört hasar fonksiyonu ve `synthesize_damage`
- [ ] Şiddet kontrolü (hedef alan oranı)
- [ ] `OnTheFlyDamageDataset` (rastgele 256 crop + hasar)
- [ ] `FixedDamageDataset` + `scripts/prepare_data.py` ile val/test'in diske yazılması
- [ ] Görselleştirme: 4 tür × 3 şiddet örnek ızgarası → `report/figures/damage_examples.png`
- [ ] Testler: maske ikili/sınıf değerleri geçerli mi, alan oranı şiddet aralığında mı, aynı tohum aynı çıktıyı veriyor mu
- [ ] Rapor: Uygulama → veri seti alt bölümü (kaynak, lisans, boyut, ön işleme)
