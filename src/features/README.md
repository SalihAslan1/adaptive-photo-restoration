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

## Karmaşıklık (rapora)
Bağlı bileşenler, mesafe dönüşümü ve iskelet $O(HW)$. Toplam özellik çıkarımı $O(HW)$.

## Yapılacaklar
- [ ] `extract_features` + `FEATURE_GROUPS`
- [ ] Boş maskede (hasar yok) tanımlı değerler döndürme (sıfır, NaN değil)
- [ ] Val/test için toplu çıkarım → `results/features_{split}_{mask_source}.csv`
- [ ] Özellik dağılımları (şiddete göre kutu grafiği): rapor için
- [ ] Testler: 3 px kalınlığında çizilmiş çizgide `width_mean ≈ 3`; dolu karede `solidity ≈ 1`
