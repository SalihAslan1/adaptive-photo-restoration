# results/ — Sonuçlar

**Sorumlu:** Kişi B (tablolar ve şekiller), A seçici tablolarını ekler.

## Yapı
```
results/
├── raw/            # örnek başına ham CSV'ler (git'e girmez, Drive'da)
├── logs/           # eğitim logları (epoch başına), öğrenme eğrileri için
├── features_*.csv  # A: özellik tabloları
├── tables/         # rapora girecek özet tablolar (commit'lenir)
└── samples/        # örnek çıktı görüntüleri (git'e girmez)
```

## Ham benchmark CSV şeması (`raw/{split}_{mask_source}.csv`)
| Sütun | Tip | Örnek |
|---|---|---|
| `sample_id` | str | `0812_v03` |
| `source_id` | str | `0812` |
| `split` | str | `test` |
| `method` | str | `telea` / `ns` / `pconv` / `conv` |
| `seed` | int | `gt`: ağ tohumu, klasiklerde `-1` · `pred`/`pred_dilated`: **sistem tohumu N** = segmentasyon tohumu N'nin maskesi + PConv/Conv tohumu N (maske tohuma göre değiştiği için klasikler de her tohumda ayrı satır alır) |
| `mask_source` | str | `gt` / `pred` / `pred_dilated` |
| `severity` | str | `low` / `medium` / `high` |
| `types` | str | `scratch+stain` |
| `area_ratio` | float | `0.087` (GT hasar oranı) |
| `mask_ratio` | float | `0.094` (inpainting'e verilen maskenin oranı; gt'de area_ratio ile aynı) |
| `psnr`, `ssim`, `lpips` | float | tam görüntü |
| `psnr_hole`, `mae_hole`, `lpips_hole` | float | yalnızca hasarlı bölge. **Her maske kaynağında GT hasar maskesi üzerinde** hesaplanır: tahmin maskesinin kaçırdığı pikseller de cezalandırılır |
| `time_ms` | float | inpainting süresi |
| `device` | str | `cpu` / `cuda` |

İki kişi de bu şemayı kullanır: A'nın seçici kodu bu sütun adlarına göre yazılır.

## Rapora girecek tablolar (`tables/`)
| Dosya | İçerik | Sorumlu |
|---|---|---|
| `segmentation.csv` | Dice/IoU, sınıf ve şiddet bazında, ortalama ± std | A |
| `methods_by_severity.csv` | Yöntem × şiddet: MAE_hole, LPIPS_hole, PSNR, SSIM, süre + Wilcoxon p | B |
| `systems_test.csv` | Sabit / rastgele / kural / RF / Oracle karşılaştırması | A |
| `ablation_features.csv` | Özellik alt kümeleri | A |
| `ablation_pconv.csv` | PConv vs Conv U-Net | B |
| `ablation_mask.csv` | gt / pred / pred_dilated | B |

## Şekiller (`report/figures/` altına yazılır)
- Hasar örnekleri ızgarası (A) · öğrenme eğrileri (A + B) · kalite–süre dağılımı (B)
- Şiddete göre yöntem performansı (B) · RF özellik önemleri (A) · karışıklık matrisi (A)
- Nitel karşılaştırma ızgarası: girdi / maske / Telea / NS / PConv / adaptif / GT (B)
- Başarısızlık örnekleri (B)
