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
| `predict.py` | `predict_mask(model, image)` ve tüm küme için toplu tahmin |

## Matematik (rapora)
- Kayıp: $L = L_{CE}^{w} + \lambda \left(1 - \frac{2\sum p\,g + \epsilon}{\sum p + \sum g + \epsilon}\right)$
- Metrikler: $\text{Dice} = \frac{2|P\cap G|}{|P|+|G|}$, $\text{IoU} = \frac{|P\cap G|}{|P\cup G|}$, sınıf başına ve binary
- Karmaşıklık: bir ileri geçiş $O(HW \sum_l C_l^2 k^2 / 4^{l})$, yani piksel sayısında doğrusal

## Eğitim
- `python scripts/train_segmentation.py --seed {0,1,2}`
- Checkpoint: `checkpoints/segmentation/seed{N}/best.pt`
- Log: epoch başına train loss, val loss, val Dice → `results/logs/seg_seed{N}.csv` (öğrenme eğrisi için)

## Çıktılar (B ve seçici buna bağlı)
`data/processed/{val,test}/{sample_id}/pred_mask_seed{N}.png` ve `pred_class_seed{N}.png`

## Yapılacaklar
- [ ] U-Net + kayıp
- [ ] Eğitim script'i, 3 tohum (GPU'da tahmini ~20 dk/tohum)
- [ ] Val/test tahmin maskeleri (`scripts/predict_masks.py`)
- [ ] Dice/IoU tablosu: sınıf başına ve şiddete göre, ortalama ± std
- [ ] Öğrenme eğrisi grafiği
- [ ] Hata örnekleri: hangi hasar türü kaçıyor? (leke ve doku karışıklığı beklenir)
- [ ] Test: boş maskede Dice tanımlı mı, çıktı şekli `H×W` mi
- [ ] Rapor: Yöntem → U-Net ve kayıp alt bölümü
