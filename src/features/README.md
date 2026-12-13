# src/features/ — Hasar özelliklerinin çıkarımı

**Sorumlu:** Kişi A · **Bitiş:** Cumartesi öğle

## Amaç
Bir (görüntü, maske) çiftinden seçicinin karar vereceği sayısal özellik vektörünü çıkarmak.
Seçici hem GT hem de tahmin maskesiyle çalışabilmelidir.

## Dosya
`extract.py` → `extract_features(image, mask, class_mask=None) -> dict[str, float]`

## Özellikler
| Grup | Özellik | Nasıl |
|---|---|---|
| **Alan** | `area_ratio` | $\lvert M\rvert / HW$ |
| | `n_components` | `cv2.connectedComponents` |
| | `largest_cc_ratio` | En büyük bileşenin alanı / toplam hasar alanı |
| **Genişlik** | `width_mean`, `width_max` | Mesafe dönüşümü (`cv2.distanceTransform`) iskelet üzerinde: $w \approx 2\cdot DT$ |
| **Geometri** | `elongation` | Moment matrisi özdeğer oranı $\lambda_1/\lambda_2$ (bileşen alanıyla ağırlıklı ortalama) |
| | `solidity` | Alan / dışbükey zarf alanı |
| | `compactness` | $P^2 / (4\pi A)$ |
| **Bağlam** | `ring_grad_mean` | Maskenin ~7 px genişletilmiş halkasında ortalama gradyan büyüklüğü (Sobel). Klasik yöntemler dokulu bölgede zorlanır. |
| | `ring_var` | Aynı halkada yoğunluk varyansı |
| **Tür** | `frac_scratch`, `frac_tear`, `frac_stain`, `frac_missing` | `class_mask` varsa sınıf oranları |

Özellik grupları ablasyonda kullanılacağı için `FEATURE_GROUPS` sözlüğünde tanımlanmalı:
```python
FEATURE_GROUPS = {"area": [...], "width": [...], "geometry": [...], "context": [...], "type": [...]}
```

## Uygulama notları
- Genişlik `w ≈ 2·DT − 1` (k px çizgide w = k; testli). `elongation` ve `compactness` [1, 1000] aralığına kırpılır.
- Tür oranları hasarlı pikseller içindeki paydır (toplamı 1). `class_mask` yoksa 0.
- Toplu çıkarım: `python scripts/extract_features.py` (val+test × gt/pred/pred_dilated, ~40 s).
  Tohum sütunu benchmark CSV'siyle aynı anlamda: `gt` → -1, `pred`/`pred_dilated` → segmentasyon tohumu N.
  `gt_area_ratio` gerçek hasar oranıdır; özellik olan `area_ratio` seçiciye verilen maskeden gelir.
- Kontrol (val): NaN yok. Tahmin maskesinden çıkan özellikler GT'dekilerle neredeyse aynı (korelasyon ≥ 0.93),
  tek istisna `n_components` (0.55): tahmin maskesindeki küçük sahte parçalar bileşen sayısını şişirir.
  Tek türlü örneklerde medyan genişlik çizik 3.6 · yırtık 10.8 · eksik 16.4 · leke 33.8 px; uzama çizikte 25, lekede 2.4.

## Karmaşıklık (rapora)
Bağlı bileşenler, mesafe dönüşümü ve iskelet $O(HW)$. Toplam özellik çıkarımı $O(HW)$.

## Yapılacaklar
- [x] `extract_features` + `FEATURE_GROUPS`
- [x] Boş maskede (hasar yok) tanımlı değerler döndürme (sıfır, NaN değil)
- [x] Val/test için toplu çıkarım → `results/features_{split}_{mask_source}.csv`
- [ ] Özellik dağılımları (şiddete göre kutu grafiği): rapor için
- [x] Testler: 3 px kalınlığında çizilmiş çizgide `width_mean ≈ 3`; dolu karede `solidity ≈ 1`
