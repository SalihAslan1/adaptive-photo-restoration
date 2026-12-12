# src/segmentation/ — Hasar segmentasyonu U-Net'i

**Sorumlu:** Kişi A · **Bitiş:** eğitim Cuma gecesi, değerlendirme Cumartesi sabahı

## Amaç
Hasarlı görüntüden her piksel için hasar sınıfını tahmin etmek. Binary maske, tüm hasar
sınıflarının birleşimidir (`class_mask > 0`).

## Dosyalar
| Dosya | İçerik |
|---|---|
| `unet.py` | Standart U-Net: 4 seviye, 32→256 kanal, BatchNorm + ReLU, çıktıda 5 sınıf logit |
| `losses.py` | `CrossEntropy + Dice` (sınıf ağırlıklı; hasarlı pikseller az olduğu için) |
| `train.py` | Eğitim döngüsü: AMP, AdamW, cosine LR, val Dice'a göre en iyi checkpoint |
| `metrics.py` | `dice`, `iou` (örnek başına) ve `ConfusionMatrix` (küme geneli, sınıf başına + binary). B de buradan içe aktarabilir. |
| `predict.py` | `load_model(ckpt)`, `predict_mask(model, image)`, `dilate_mask(mask, px)` (pred_dilated kaynağı) |
| `evaluate.py` | `predict_split`: kümede toplu tahmin + maskeleri yazma + Dice/IoU; `summarize`: ortalama ± std |
| `plots.py` | `learning_curves`: 3 tohumun öğrenme eğrisi → `report/figures/seg_learning_curves.png` |

## Matematik (rapora)
- Kayıp: $L = L_{CE}^{w} + \lambda \left(1 - \frac{2\sum p\,g + \epsilon}{\sum p + \sum g + \epsilon}\right)$
- Metrikler: $\text{Dice} = \frac{2|P\cap G|}{|P|+|G|}$, $\text{IoU} = \frac{|P\cap G|}{|P\cup G|}$, sınıf başına ve binary
- Karmaşıklık: bir ileri geçiş $O(HW \sum_l C_l^2 k^2 / 4^{l})$, yani piksel sayısında doğrusal

## Eğitim
**Uygulama kararları** (`configs/default.yaml → segmentation`):
- U-Net 3.35M parametre; bf16 AMP, AdamW (wd 1e-4), 1 epoch ısınma + kosinüs LR, 12 DataLoader işçisi.
- CE sınıf ağırlıkları `[1, 8, 5.2, 5.2, 4.8]`: train örneklerindeki piksel frekanslarının ters karekökü.
- Dice kaybı yalnızca hasar sınıfları (1–4) üzerinde. En iyi checkpoint **val binary Dice**'a göre seçilir,
  çünkü restorasyon binary maskeyi kullanır; sınıf başına Dice de loglanır.
- Checkpoint'te `git_commit` alanı `git describe --dirty` çıktısıdır.
- İlk deneme: 3 epoch'ta val binary Dice 0.96, epoch ~30–40 s → 30 epoch ≈ 15–20 dk/tohum.
  Sentetik hasarı ayırt etmek kolay; gerçek eski fotoğraflarda bu skor beklenmemeli (raporda tartışılacak).
- Gece kuyruğu: `powershell -ExecutionPolicy Bypass -File scripts/run_all_training.ps1 -Steps seg`
- `python scripts/train_segmentation.py --seed {0,1,2}`
- Checkpoint: `checkpoints/segmentation/seed{N}/best.pt`
- Log: epoch başına train loss, val loss, val Dice → `results/logs/seg_seed{N}.csv` (öğrenme eğrisi için)

## Sonuçlar (test, 3 tohum, ortalama ± std) → `results/tables/segmentation.csv`
| Grup | Binary Dice | Binary IoU | Çizik | Yırtık | Leke | Eksik |
|---|---|---|---|---|---|---|
| Tümü | 0.9941 ± 0.0020 | 0.9884 ± 0.0039 | 0.9833 | 0.9975 | 0.9943 | 0.9886 ± 0.0059 |
| Düşük | 0.9755 ± 0.0186 | 0.9526 ± 0.0354 | 0.9859 | 0.9961 | 0.9888 | 0.9358 ± 0.0629 |
| Orta | 0.9959 ± 0.0001 | 0.9918 ± 0.0003 | 0.9896 | 0.9976 | 0.9958 | 0.9954 |
| Yüksek | 0.9961 ± 0.0003 | 0.9923 ± 0.0006 | 0.9750 | 0.9977 | 0.9944 | 0.9935 |

**Başarısızlık örnekleri** (`results/seg_per_sample_test.csv`, tohum başına 4–5 örnekte Dice < 0.9):
neredeyse siyah görüntüde karanlık alanların "eksik bölge" sanılması (0828_v00, yanlış alarm %86),
koyu zemin üzerinde soluk leke (0900_v00), eskitilmiş beyaz zeminde 1 px çizik (0844_v08),
görüntü kenarındaki parlak şeridin leke sanılması (0884_v07). Düşük şiddetteki büyük std bu birkaç örnekten gelir.

## Çıktılar (B ve seçici buna bağlı)
`data/processed/{val,test}/{sample_id}/pred_mask_seed{N}.png` ve `pred_class_seed{N}.png`

## Yapılacaklar
- [x] U-Net + kayıp
- [x] Eğitim script'i, 3 tohum (GPU'da tahmini ~20 dk/tohum)
- [x] Val/test tahmin maskeleri (`scripts/predict_masks.py`)
- [x] Dice/IoU tablosu: sınıf başına ve şiddete göre, ortalama ± std
- [x] Öğrenme eğrisi grafiği
- [x] Hata örnekleri: hangi hasar türü kaçıyor? (leke ve doku karışıklığı beklenir)
- [x] Test: boş maskede Dice tanımlı mı, çıktı şekli `H×W` mi
- [ ] Rapor: Yöntem → U-Net ve kayıp alt bölümü
