# src/evaluation/ — Metrikler, benchmark ve analiz

**Sorumlu:** Kişi B · **Bitiş:** val benchmark Cumartesi öğle (A'nın seçicisi buna bağlı), test Cumartesi akşam

## Dosyalar
| Dosya | İçerik |
|---|---|
| `metrics.py` | `compute_metrics(pred, gt, mask) -> dict` ve segmentasyon için `dice`, `iou` |
| `benchmark.py` | Tüm yöntemleri bir kümede çalıştırıp örnek başına satır yazan koşucu |
| `analysis.py` | Gruplu tablolar (yöntem × şiddet × tür), ortalama ± std, Wilcoxon testi |
| `plots.py` | Öğrenme eğrileri, kalite–süre dağılım grafiği, şiddete göre çizgi grafiği, örnek ızgaraları |

## Metrikler
| Metrik | Tanım | Not |
|---|---|---|
| PSNR | $10\log_{10}(255^2/\text{MSE})$ | Tam görüntü. `skimage.metrics.peak_signal_noise_ratio` |
| SSIM | Wang 2004 | Tam görüntü, `channel_axis=-1` |
| LPIPS | Zhang 2018, AlexNet | Tam görüntü + **hasarlı bölge** (`lpips_hole`): `lpips.LPIPS(spatial=True)` ile uzamsal harita alınır, maske üzerinde ortalanır |
| MAE_hole | $\frac{1}{\lvert M\rvert}\sum_{M}\lvert \hat I - Y\rvert$ | **Asıl kalite metriği**, 0–255 ölçeğinde |
| PSNR_hole | Yalnızca maskeli piksellerde MSE | Ek |
| Süre | ms, `Timer` ile | GPU'da 5 ısınma turu, ardından `synchronize` |
| Dice / IoU | Segmentasyon | Sınıf başına ve binary |

> Tam görüntü PSNR'ı sağlam piksellerin etkisiyle şişer (birleştirmeden sonra onlar hatasızdır).
> Bu yüzden asıl karşılaştırma hasarlı bölge metrikleriyle yapılır.

## Benchmark
```powershell
python scripts/run_benchmark.py --split val  --mask-source gt
python scripts/run_benchmark.py --split val  --mask-source pred
python scripts/run_benchmark.py --split test --mask-source pred_dilated
```
Döngü: her örnek × her yöntem {telea, ns, pconv, conv} × her tohum (klasikler tohumdan bağımsız, bir kez).
Çıktı satır şeması → [results/README.md](../../results/README.md).

## Hipotez testi (H1)
- Yöntem × şiddet tablosu: her hücrede ortalama ± std (3 tohum)
- Her şiddet seviyesinde Telea ile PConv arasında görüntü bazında **eşleştirilmiş Wilcoxon** testi (`scipy.stats.wilcoxon`) → p-değeri
- Kalite–süre grafiği: x = log(süre), y = LPIPS_hole, renk = yöntem, şekil = şiddet

## Ablasyonlar (B)
1. **Kısmi evrişim:** PConv vs Conv U-Net (aynı mimari) → şiddete göre MAE_hole
2. **Maske doğruluğu:** her yöntem × {gt, pred, pred_dilated}. Kaçırılan hasar pikselleri çıktıda aynen kalır.

## Başarısızlık analizi (Pazar)
- Adaptif sistemin en kötü 10 test örneği: girdi / maske / tahmin maskesi / çıktı / GT
- Her biri için neden: maske kaçırdı mı, seçici yanlış yöntemi mi seçti, yoksa hasar yöntemin yapabileceğinden büyük müydü?
  Sonuçlar A'nın özellik değerleriyle birlikte yorumlanır.

## Sonuçlar (test; `python scripts/make_report_tables.py`)
Benchmark süreleri CPU'da (`scripts/run_all_benchmarks.ps1`, ağlar `--device cpu`), LPIPS GPU'da.

| Yöntem (gt maske) | LPIPS_hole düşük / orta / yüksek / tümü | MAE_hole tümü | Süre (ms) |
|---|---|---|---|
| Telea | 0.158 / 0.275 / 0.366 / **0.266** | 15.57 | 6.0 |
| NS | 0.155 / 0.272 / 0.361 / **0.262** | **15.27** | 6.2 |
| PConv (3 tohum) | 0.146 / 0.254 / 0.353 / **0.251 ± 0.011** | 18.16 ± 0.07 | 23.5 |
| Conv (1 tohum, 32 epoch) | 0.138 / 0.237 / 0.334 / **0.236** | 19.21 | 16.9 |

- **H1 (LPIPS):** PConv her şiddette Telea/NS'den iyi (eşli Wilcoxon, tümü p < 1e-4; düşükte fark küçük, NS–PConv p = 0.04).
  **MAE'de tersi:** klasikler her şiddette ~2.5 birim daha iyi (p < 1e-10). Ağ dokuyu algısal olarak daha iyi
  üretiyor, ama ortalama piksel hatası daha yüksek. → `wilcoxon_{gt,pred}.csv`
- **Kısmi evrişim ablasyonu:** aynı tohumda Conv, LPIPS'te PConv'dan iyi (0.236 vs 0.265), MAE'de kötü (19.2 vs 18.1)
  ve CPU'da daha hızlı. Tek tohum ve daha kısa eğitim olduğu için kesin üstünlük iddia edilmez. → `pconv_vs_conv.csv`
- **Maske ablasyonu:** gt → pred kaybı küçük (PConv LPIPS 0.251 → 0.258; segmentasyon Dice 0.994).
  `pred_dilated` (3 px) bütün yöntemleri belirgin kötüleştiriyor (PConv 0.326): maske zaten isabetli olduğundan
  genişletme yalnızca bağlam piksellerini siliyor. → `mask_ablation.csv`
- **Başarısızlık analizi** (`failures.csv`, `report/figures/failures.png`): adaptif sistemin (RF, tohum 0) en kötü 8 örneğinin
  6'sında hata seçicide: büyük, tek parça lekelerde (alan %20–30) Telea seçilmiş, PConv gerekirdi. Maske hatası
  yok (Dice ≥ 0.987). Kalan 2 örnekte hasar her yöntem için fazla büyük.

## Yapılacaklar
- [ ] `metrics.py` + testler (aynı görüntüde PSNR=∞ ya da tavan değeri, MAE=0; SSIM=1)
- [ ] `benchmark.py` (kaldığı yerden devam edebilsin, CSV'ye satır satır yazsın)
- [ ] Val benchmark'ı (GT maske), Cumartesi sabahı → A'ya haber ver
- [x] Val + test benchmark'ı (pred, pred_dilated)
- [x] `analysis.py`: tablolar + Wilcoxon
- [x] `plots.py`: rapor ve sunum şekilleri → `report/figures/`
- [x] Başarısızlık analizi ızgarası
- [ ] Rapor: Deneysel Sonuçlar bölümü
