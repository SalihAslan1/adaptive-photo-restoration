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
- Örneklerin %30'unda (`damage.aging_prob`) global "eski fotoğraf" efekti: sepya, kontrast düşürme, film greni, vinyet.
  **Karar: efekt hem girdiye hem GT'ye uygulanır, yani hasar sayılmaz.** Yalnızca girdiye uygulansaydı maske
  dışındaki pikseller de bozuk olurdu; bu hem `Î = M⊙Ŷ + (1−M)⊙X` birleştirmesiyle hem de "maske = hasarın
  tamamı" sözleşmesiyle çelişirdi. Raporda bu şekilde belirtilir.
- Türler üst üste binebilir. Çakışan pikselde son eklenen türün sınıfı yazılır.
- Kenar yumuşatma yalnızca maskenin **içinde** yapılır: maske dışındaki pikseller temiz görüntüyle birebir aynıdır.

## Uygulama kararları
- Bir örnekte 1 / 2 / 3 tür olma olasılığı 0.5 / 0.35 / 0.15 (`damage.n_types_probs`).
- Karışık örneklerde çiziklerin payı en fazla %5 alan (`damage.scratch_max_share`). Otomatik tür seçiminde
  "yalnızca çizik + yüksek şiddet" elenir: 1–5 px çiziklerle %15–30 alan gerçekçi değil. `types=["scratch"]`
  açıkça istenirse yine üretilir.
- Üretim: hedef oran `t ~ U(alt, üst)`, türlere Dirichlet ile pay dağıtılır, birleşik maske t'ye ulaşana kadar
  öğe eklenir. Üst sınırı aşacak öğe reddedilip küçültülür. Sonuç her zaman şiddet aralığındadır (testli).
- Val/test: her örneğin kendi tohumu `default_rng([1234, kaynak_no, varyant])`, şiddet
  `(varyant + kaynak_no) % 3` ile dengeli. Sonuç işçi sayısından ve sıradan bağımsızdır.
- Train: `OnTheFlyDamageDataset`, rastgele kırpma + yatay çevirme + eskitme + hasar. Kaynaklar
  `data/cache/train_npy/` altından mmap ile okunur (~5.5 GB, `prepare_data.py` oluşturur).
  8 işçiyle ~130 örnek/s (darboğaz hasar üretimi, ~37 ms/örnek); daha fazla işçi kullanılabilir (16 çekirdek).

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
- [x] `split.py` + `data/splits.json`
- [x] Dört hasar fonksiyonu ve `synthesize_damage`
- [x] Şiddet kontrolü (hedef alan oranı)
- [x] `OnTheFlyDamageDataset` (rastgele 256 crop + hasar)
- [x] `FixedDamageDataset` + `scripts/prepare_data.py` ile val/test'in diske yazılması
- [x] Görselleştirme: 4 tür × 3 şiddet örnek ızgarası → `report/figures/damage_examples.png`
- [x] Testler: maske ikili/sınıf değerleri geçerli mi, alan oranı şiddet aralığında mı, aynı tohum aynı çıktıyı veriyor mu
- [ ] Rapor: Uygulama → veri seti alt bölümü (kaynak, lisans, boyut, ön işleme)
