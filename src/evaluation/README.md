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

## Yapılacaklar
- [ ] `metrics.py` + testler (aynı görüntüde PSNR=∞ ya da tavan değeri, MAE=0; SSIM=1)
- [ ] `benchmark.py` (kaldığı yerden devam edebilsin, CSV'ye satır satır yazsın)
- [ ] Val benchmark'ı (GT maske), Cumartesi sabahı → A'ya haber ver
- [ ] Val + test benchmark'ı (pred, pred_dilated)
- [ ] `analysis.py`: tablolar + Wilcoxon
- [ ] `plots.py`: rapor ve sunum şekilleri → `report/figures/`
- [ ] Başarısızlık analizi ızgarası
- [ ] Rapor: Deneysel Sonuçlar bölümü
