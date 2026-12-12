# data/ — Veri seti

**Sorumlu:** Kişi A · Bu klasördeki veriler **git'e girmez**. Yalnızca `README.md` ve `splits.json` commit'lenir.

## İndirme
DIV2K resmi sayfası: https://data.vision.ee.ethz.ch/cvl/DIV2K/
- `DIV2K_train_HR.zip`: 800 görüntü (~3.5 GB)
- `DIV2K_valid_HR.zip`: 100 görüntü (~0.4 GB)

Zip'ler `data/raw/` altına açılır:
```
data/raw/DIV2K_train_HR/0001.png ... 0800.png
data/raw/DIV2K_valid_HR/0801.png ... 0900.png
```

**Lisans:** DIV2K yalnızca akademik araştırma amacıyla serbesttir (Agustsson & Timofte, CVPRW 2017).
Bu bilgi raporun Uygulama ve Etik bölümlerine yazılır.

## Ayrım
| Küme | Kaynak | Görüntü | Örnek | Kullanım |
|---|---|---|---|---|
| train | DIV2K_train (tohumlu karıştırmada ilk 700) | 700 | Her epoch'ta anlık üretilir | U-Net ve PConv eğitimi |
| val | DIV2K_train (kalan 100) | 100 | 100 × 20 = 2000 (diskte, sabit) | Erken durdurma, eşik araması, RF eğitimi |
| test | DIV2K_valid | 100 | 100 × 10 = 1000 (diskte, sabit) | **Yalnızca** son değerlendirme |

`splits.json` hangi kaynak görüntünün hangi kümede olduğunu tutar. Ayrım kaynak görüntüye göre yapıldığı için
**aynı fotoğrafın patch'leri farklı kümelere düşmez.**

## Üretilmiş veri yapısı
```
data/processed/
├── val/
│   └── 0042_v07/                 # {source_id}_v{variant}
│       ├── clean.png             # GT, 256×256 RGB
│       ├── damaged.png           # hasarlı girdi
│       ├── mask.png              # sınıf maskesi (0–4), binary = mask > 0
│       ├── meta.json             # tür, şiddet, alan oranı, crop konumu, tohum
│       ├── pred_mask_seed0.png   # A: segmentasyon tahmini (binary)
│       └── pred_class_seed0.png  # A: segmentasyon tahmini (sınıf)
└── test/
    └── ...
```
Ayrıca her küme için `index.csv`: `sample_id, source_id, variant, severity, types, area_ratio, aged`.

**Üretilen kümeler (data_seed=1234):** val 2000 örnek (düşük 669 / orta 661 / yüksek 670), test 1000 örnek
(334 / 333 / 333). Tür başına örnek sayısı dengeli (val: çizik 732, yırtık 832, leke 863, eksik 854);
örneklerin ~%30'u eskitilmiş. `data/cache/train_npy/`: train kaynaklarının .npy kopyası (git'e girmez).

## Yapılacaklar
- [x] DIV2K indirme (ikimiz de ayrı ayrı indiriyoruz; `prepare_data.py` aynı tohumla aynı çıktıyı üretir)
- [x] `splits.json` oluşturup commit'leme
- [x] `python scripts/prepare_data.py` ile val/test kümelerini üretme
- [ ] Ekibe `index.csv` istatistiklerini paylaşma: şiddet ve tür dağılımı dengeli mi?
