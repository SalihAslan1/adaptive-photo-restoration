# src/inpainting/ — Restorasyon yöntemleri

**Sorumlu:** Kişi B · **Bitiş:** kod Cuma akşam, PConv eğitimi Cuma gecesi, Conv ablasyonu Cumartesi gecesi

## Amaç
Ortak bir arayüzle dört inpainting yöntemi sunmak:
```python
inpainter = get_inpainter("pconv", checkpoint="checkpoints/inpainting/pconv/seed0/best.pt")
restored = inpainter(damaged_rgb_uint8, mask_uint8)   # mask: 1 = hasarlı
```
Her yöntemin çıktısı **birleştirilmiş** olarak döner: $\hat I = M\odot\hat Y + (1-M)\odot X$.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `__init__.py` | `get_inpainter(name, **kwargs)` fabrikası |
| `classical.py` | `TeleaInpainter`, `NSInpainter` → `cv2.inpaint(..., cv2.INPAINT_TELEA / cv2.INPAINT_NS)` |
| `pconv.py` | `PartialConv2d` katmanı + `PConvUNet` |
| `conv_unet.py` | Aynı mimari, normal `Conv2d` ile; girdi = hasarlı görüntü ⊕ maske (4 kanal). **Ablasyon için.** |
| `losses.py` | Liu ve ark. kaybı: valid, hole, perceptual (VGG16), style (Gram), TV |
| `train.py` | Eğitim döngüsü: AMP, Adam, train için anlık hasar üretimi (A'nın `OnTheFlyDamageDataset`'i) |

## Matematik (rapora)
**Telea [Telea 2004]:** Hızlı yürüme yöntemi (FMM) ile delik sınırından içeri doğru ilerler.
Her piksel, komşularının yön, mesafe ve seviye çizgisi ağırlıklı ortalamasıyla doldurulur.
Karmaşıklık: $O(n\log n)$ (n = hasarlı piksel sayısı, öncelik kuyruğu).

**Navier-Stokes [Bertalmío 2001]:** Görüntü yoğunluğu akım fonksiyonu olarak ele alınır. İzofotlar
(eş yoğunluk çizgileri) sıkıştırılamaz akışkan denklemleriyle deliğe taşınır:
$\partial_t \omega + v\cdot\nabla\omega = \nu\Delta\omega$, $\omega = \Delta I$. Karmaşıklık: iterasyon başına $O(n)$.

**Partial Convolution [Liu 2018]:**
$$
x' = \begin{cases} W^\top (X\odot M)\,\dfrac{\mathrm{sum}(\mathbf 1)}{\mathrm{sum}(M)} + b, & \mathrm{sum}(M)>0\\[4pt] 0, & \text{aksi halde}\end{cases}
\qquad
m' = \mathbb 1\!\left[\mathrm{sum}(M)>0\right]
$$
Kayıp:
$$L = L_{valid} + 6L_{hole} + 0.05L_{perc} + 120(L_{style,out}+L_{style,comp}) + 0.1L_{tv}$$
Karmaşıklık: katman başına $O(HW\,C_{in}C_{out}k^2)$. Maske güncellemesi ek $O(HWk^2)$.

## Mimari (hız için inceltilmiş)
- Encoder: 7 PConv katmanı, stride 2. Kanallar 32→64→128→256→256→256→256. İlk çekirdekler 7×7 ve 5×5, sonrakiler 3×3.
- Decoder: nearest upsample + skip concat (görüntü ve maske birlikte) + PConv, LeakyReLU(0.2)
- Girdi 256×256. Orijinal makaledeki 512 çözünürlük ve 64 tabanlı kanal yerine hız için küçültüldü. Bu raporda gerekçelendirilecek.
- BN: ilk 1–2 saat açık, son epoch'larda encoder BN dondurulur (makaledeki ince ayar adımı, zaman kalırsa)

## Eğitim
- `python scripts/train_inpainting.py --model pconv --seed {0,1,2}` (tahmini ~60–80 dk/tohum)
- `python scripts/train_inpainting.py --model conv --seed {0,1,2}` (ablasyon; zaman yetmezse 1 tohum)
- Eğitimde maske = **GT maske**. Değerlendirmede GT ve tahmin maskesi ayrı ayrı denenir.
- Checkpoint: `checkpoints/inpainting/{pconv,conv}/seed{N}/best.pt`
- Log: `results/logs/{model}_seed{N}.csv` (öğrenme eğrisi)

## Yapılacaklar
- [x] `classical.py`. Not: `inpaintRadius=3`, `cv2.inpaint` BGR ister.
- [x] `PartialConv2d` + birim testi: tamamen geçerli maskede normal Conv2d ile aynı sonucu vermeli
- [x] `PConvUNet` + `losses.py`
- [x] Eğitim script'i + öğrenme eğrisi logu
- [x] 3 tohumla PConv eğitimi (Cuma gecesi)
- [x] `conv_unet.py` + ablasyon eğitimi (yalnız tohum 0; 20 dk süre bütçesiyle 32/40 epoch)
- [x] Test: çıktıda maskesiz pikseller girdiyle birebir aynı (birleştirme doğru mu?)
- [ ] Rapor: Yöntem → Telea, NS, PConv alt bölümleri + Uygulama → hiperparametre tablosu
