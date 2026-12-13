# Rapor malzemeleri (hocanın şablonuna göre, sayılar hazır)

Şablon: `BIL458_Proje_Rapor_Sablonu.pdf`. Bölüm sırası **değiştirilmez**: Kapak → Özet → 1 Giriş → 2 Yöntem → 3 Uygulama →
4 Deneysel Sonuçlar → 5 Tartışma → 6 Test Süreçleri ve Etik → 7 Sonuç ve Öneriler → Kaynakça (IEEE) → Ek A. Kod.
Kapak ve kaynakça hariç 8–15 sayfa. Bütün sayılar `results/tables/` dosyalarından; ≥ 3 tohum ortalama ± std.

## Kapak
| Ekip üyesi | Öğrenci no | Katkı (görev dağılımı) |
|---|---|---|
| Salih Kerim ASLAN | 23120205009 | veri ve hasar sentezi, segmentasyon, özellikler, seçiciler, notebook, rapor %__ |
| Ahmet Emin ÇAKIR | 23120205007 | Telea/NS/PConv, metrikler, benchmark, değerlendirme, sunum %__ |

Proje başlığı: **Hasar Türü ve Şiddetine Dayalı Adaptif Fotoğraf Restorasyonu** · Dersi veren: Doç. Dr. Murat GEZER ·
Teslim tarihi: 13.12.2026 · Notebook: `BIL458_Adaptif_Restorasyon.ipynb`, repo: https://github.com/SalihAslan1/adaptive-photo-restoration

## Özet (taslak, ~210 kelime; kaynak/şekil/kısaltma açıklaması yok)
Eski fotoğraflardaki çizik, yırtık, leke ve eksik bölgeler arşivlerin dijitalleştirilmesinde elle onarım gerektiren yaygın
hasarlardır; tek bir restorasyon yöntemi ise her hasar tipinde hem kaliteli hem hızlı değildir. Bu çalışmada hasarı önce bir
U-Net ile piksel düzeyinde bölütleyen, hasar maskesinden alan, genişlik, geometri, bağlam ve tür bilgisini içeren on dört
özellik çıkaran ve bu özelliklere göre Telea, Navier–Stokes ya da kısmi evrişimli U-Net yöntemlerinden birini seçen adaptif
bir sistem önerilmiştir. Seçici, yeterli kalitedeki en hızlı yöntemi tahmin edecek şekilde kural tabanlı ve rastgele orman
olarak eğitilmiştir. Deneyler DIV2K görüntülerine dört tür ve üç şiddette sentetik hasar eklenerek, kaynak görüntüye göre
ayrılmış eğitim, doğrulama ve test kümelerinde, üç tohumla yapılmıştır. Hasar bölütlemesi testte 0,9941 ± 0,0020 Dice
değerine ulaşmıştır. Rastgele orman seçicisi, her zaman kısmi evrişimli ağı kullanmaya göre hasarlı bölgedeki algısal
hatayı 0,2584 ± 0,0105'ten 0,2455 ± 0,0067'ye düşürmüş ve inpainting süresini yüzde 36 kısaltmıştır; fark her tohumda
istatistiksel olarak anlamlıdır. Buna karşın seçim maliyeti eklendiğinde toplam süre kısmi evrişimli ağdan biraz uzundur ve
seçici doğruluğu ulaşılabilir üst sınırın gerisindedir. Sonuçlar, hasar özelliklerine dayalı yöntem seçiminin kalite ve hız
arasında tek bir yöntemden daha iyi bir denge kurabildiğini göstermektedir.

**Anahtar kelimeler:** görüntü onarımı (inpainting), hasar bölütleme, kısmi evrişim, uyarlanabilir yöntem seçimi, rastgele orman

## 1. Giriş: araştırma sorusu ve katkılar
**Araştırma sorusu:** Hasarın türü ve şiddeti (maske geometrisi ve çevresinin dokusu) bilindiğinde, her görüntü için
"yeterli kalitedeki en hızlı" restorasyon yöntemini seçen adaptif bir sistem, tek bir yöntemi her yerde kullanmaya göre
daha iyi bir kalite–süre dengesi sağlar mı?
- **H1:** Küçük ve ince hasarlarda klasik yöntemler derin öğrenmeye yakın kaliteyi çok daha kısa sürede verir; geniş
  hasarlarda PConv belirgin şekilde daha iyidir. → *Kısmen destekleniyor* (düşük şiddette LPIPS 0,155 vs 0,146, ~10× hızlı;
  yüksek şiddette PConv yalnızca LPIPS'te ve küçük farkla önde, MAE'de geride).
- **H2:** Adaptif sistem kalite–süre ödünleşiminde her sabit yöntemden ve rastgele seçimden daha iyidir. → *Kısmen*
  (kural tabanlı seçici hep-PConv'u iki eksende de geçiyor; RF en iyi kaliteyi veriyor ama seçim maliyetiyle 2,6 ms yavaş).

**Katkılar:**
- Dört tür × üç şiddette, maske dışını birebir koruyan tekrarlanabilir sentetik hasar üreteci ve 5 sınıflı hasar bölütleme.
- Hasar maskesinden 14 özellik ve "ε içindeki en hızlı yöntem" etiketiyle eğitilen kural tabanlı ve RF seçiciler.
- Üç tohumlu, CPU süreli kapsamlı karşılaştırma: sabit yöntemler, rastgele, Oracle; özellik, maske ve kısmi evrişim ablasyonları.
- Başarısızlık analizi: hataların çoğunun seçiciden (büyük lekelerde Telea seçimi) kaynaklandığının gösterilmesi.

## 2. Yöntem
Denklemler (notebook §4 ile birebir): (1) segmentasyon kaybı CE_w + λ(1 − Dice), (2) kısmi evrişim ve maske güncellemesi,
(3) birleştirme Î = M ⊙ Ŷ + (1 − M) ⊙ X, (4) etiket S = {m : q_m ≤ (1+ε) min_k q_k}, y = argmin_{m∈S} t_m.
Şekil 1: `figures/pipeline.png`.

**Algoritma 1: Adaptif restorasyon**
```
Girdi: hasarlı görüntü X; U-Net f_θ; seçici g (kural ya da RF); yöntemler {Telea, NS, PConv}
1: P ← f_θ(X)                                  ▷ 5 sınıf olasılık haritası
2: C ← argmax_c P;  M ← 1[C > 0]               ▷ tür haritası ve ikili hasar maskesi
3: if M boşsa: return X
4: φ ← özellikler(X, M, C)                      ▷ 14 özellik: alan, genişlik, geometri, bağlam, tür
5: m* ← g(φ)                                    ▷ yeterli kalitedeki en hızlı yöntem tahmini
6: Ŷ ← m*(X, M)
7: return Î = M ⊙ Ŷ + (1 − M) ⊙ X
```
**Eğitim (seçici):** doğrulama kümesinde her örnek için üç yöntem çalıştırılır, q (LPIPS_hole) ve t (CPU süresi) ölçülür,
(4) ile etiket üretilir; RF hiperparametreleri kaynak görüntüye göre GroupKFold (5 kat) ile seçilir.

**2.4 Karmaşıklık** (256×256 girdi; `results/tables/complexity.csv`)
| Bileşen | Big-O | Parametre | GFLOP (MAC) | CPU ms | GPU ms |
|---|---|---|---|---|---|
| U-Net segmentasyon | O(HW Σ_l C_l² k² / 4^l) | 3,35 M | 15,5 (7,8) | 42,0 | 1,8 |
| Özellik çıkarımı | O(HW) | — | — | 2,4 | — |
| Telea (FMM) | O(n log n), n = hasarlı piksel | — | — | 5,3 | — |
| Navier–Stokes | O(k·n), k iterasyon | — | — | 5,4 | — |
| PConv U-Net | O(HW Σ_l C_in C_out k² / 4^l) | 6,45 M | 5,0 (2,5) | 25,9 | 5,3 |
| Conv U-Net (ablasyon) | aynı | 6,45 M | 4,9 (2,5) | 17,7 | 2,5 |
| RF tahmini | O(T·d), T = 300 ağaç | — | — | 8,9 | — |

Not: segmentasyon bütün sistemlerde ortak maliyettir (CPU'da 42 ms) ve sistem karşılaştırmasına eklenmemiştir.

## 3. Uygulama: Tablo 1 (Deney düzeneği)
| Özellik | Değer |
|---|---|
| Veri seti | DIV2K (Agustsson & Timofte 2017), akademik lisans; + sentetik hasar (4 tür × 3 şiddet) |
| Görüntü sayısı (eğitim/doğr./test) | 700 / 100 / 100 kaynak görüntü → epoch başına 5600 anlık örnek / 2000 / 1000 sabit örnek |
| Girdi çözünürlüğü | 256×256 rastgele yama (RGB) |
| Optimizasyon | U-Net: AdamW, η = 1e-3, wd 1e-4, yığın 16, 30 epoch, ısınma + kosinüs, bf16 · PConv: Adam, η = 2e-4, yığın 12, 40 epoch (son 8 ince ayar η = 5e-5, encoder BN donuk) · Conv: aynı, 32 epoch (20 dk bütçe) |
| Kayıp ağırlıkları | Segmentasyon CE sınıf ağırlıkları [1, 8, 5,2, 5,2, 4,8], λ_Dice = 1 · PConv: valid 1, hole 6, algısal 0,05, stil 120, TV 0,1 |
| Veri artırma | yatay çevirme (p = 0,5), eskitme (p = 0,3), her epoch yeni hasar |
| Seçici | ε = 0,05, q = LPIPS_hole; RF 300 ağaç, class_weight = balanced, GroupKFold 5 |
| Donanım / yazılım | RTX 4070 Ti SUPER 16 GB, 16 çekirdek CPU · Python 3.11.9, PyTorch 2.11 (CUDA 12.8), OpenCV, scikit-learn 1.9 |
| Süre ölçümü | yöntemler CPU'da (tek örnek), LPIPS GPU'da; ısınma 5 tur |
| Rastgele tohumlar | 0, 1, 2 (veri tohumu 1234) |

## 4. Deneysel Sonuçlar
**Tablo 2: Test kümesi, tahmin maskesi** (`selectors.csv`)
| Sistem | LPIPS_hole ↓ | MAE_hole ↓ | SSIM ↑ | Süre (ms) ↓ | Etiket doğr. |
|---|---|---|---|---|---|
| Hep Telea (temel çizgi) | 0,2767 ± 0,0004 | 16,05 ± 0,04 | 0,9420 | 6,0 | 0,234 |
| Hep NS (temel çizgi) | 0,2736 ± 0,0005 | 15,79 ± 0,04 | 0,9428 | 6,3 | 0,272 |
| Hep PConv | 0,2584 ± 0,0105 | 18,48 ± 0,04 | 0,9261 | 24,0 | 0,494 |
| Rastgele | 0,2718 ± 0,0045 | 16,80 ± 0,04 | 0,9366 | 12,1 | 0,322 |
| Kural tabanlı | 0,2548 ± 0,0097 | 17,92 ± 0,05 | 0,9278 | 23,2 | 0,553 |
| **RF (önerilen)** | **0,2455 ± 0,0067** | 16,95 ± 0,27 | 0,9348 | 26,6 (15,4 + seçim 11,2) | 0,563 |
| Oracle (üst sınır) | 0,2235 ± 0,0060 | 16,73 ± 0,17 | 0,9367 | 14,7 | 1,000 |

Ek tablo: segmentasyon (test) binary Dice 0,9941 ± 0,0020, IoU 0,9884 ± 0,0039; düşük şiddette 0,9755 ± 0,0186 (`segmentation.csv`).
Ek tablo: yöntem × şiddet ve Wilcoxon (`methods_by_severity_gt.csv`, `wilcoxon_gt.csv`).

**Tablo 3: Ablasyon** (`ablation_delta.csv`; Δ = tam sisteme göre, LPIPS'te + kötü)
| Ablasyon | LPIPS_hole | Δ | Not |
|---|---|---|---|
| Tam seçici (14 özellik) | 0,2455 | — | doğruluk 0,563 |
| – tür oranları | 0,2454 | −0,0002 | katkı yok |
| – bağlam | 0,2601 | +0,0145 | doğruluk 0,479 |
| – geometri | 0,2627 | +0,0172 | |
| yalnız alan | 0,2659 | +0,0204 | doğruluk 0,407 |
| PConv → Conv (tohum 0, gt) | 0,2653 → 0,2361 | −0,0292 | MAE +1,14 (kötü) |
| Maske: tahmin → GT | 0,2584 → 0,2511 | −0,0073 | segmentasyon hatasının bedeli |
| Maske: tahmin → +3 px | 0,2584 → 0,3256 | +0,0672 | genişletme zararlı |

**Şekiller:** Şekil 1 `pipeline.png` · Şekil 2 `seg_learning_curves.png` ve `pconv_learning_curves.png` (eğitim/doğrulama eğrileri)
· Şekil 3 `qualitative.png` (girdi | maske | Telea | NS | PConv | GT) · Şekil 4 `selector_tradeoff.png` · Şekil 5 `quality_time.png`
· Şekil 6 `selector_importance.png` / `selector_confusion.png` · Şekil 7 `failures.png` · (veri) `damage_examples.png`.

## 5. Tartışma: başarısızlık analizi (en kötü 5, `failures.csv`)
5 örneğin 4'ünde hata seçicide: alanı %20–30 olan tek parça lekelerde Telea seçilmiş (LPIPS 0,70–0,83, en iyisi 0,55–0,68);
1 örnekte hasar her yöntem için fazla büyük. Maske hatası yok (Dice ≥ 0,987). Telea/NS karışması etiket doğruluğunu düşürüyor
ama kaliteyi az etkiliyor (iki yöntem çoğu örnekte neredeyse eşit). Genellenebilirlik: sentetik hasar ve DIV2K doğa/şehir
sahneleri; gerçek eski portre fotoğraflarına aktarım test edilmedi.

## 6. Test süreçleri ve etik
- 102 birim testi (`report/pytest_output.txt`): maske dışı pikseller korunuyor; ayrım ayrık; Dice/IoU bilinen girdilerde doğru;
  PartialConv2d tamamen geçerli maskede Conv2d'ye eşit; birleştirme sağlam pikselleri değiştirmiyor; 3 px çizgide genişlik = 3;
  seçici etiket kuralı ve tek sınıflı veri. Notebook'ta ek tekrar üretilebilirlik testleri (Dice, özellikler, benchmark).
- Veri sızıntısı: ayrım kaynak görüntüye göre; RF hiperparametreleri GroupKFold(kaynak); seçici yalnız val'de eğitilip testte ölçüldü.
- Lisans/gizlilik/yanlılık: DIV2K akademik lisans (veri yeniden dağıtılmadı); demo görüntüleri kamu malı; DIV2K doğa/şehir ağırlıklı,
  yüz ve eski portre az → yanlılık; restorasyon "uydurma" içerir, arşiv/adli kullanımda orijinal saklanmalı.

## Kaynakça sırası (IEEE, metindeki ilk geçişe göre numaralandırın; künyeleri Scholar'dan doğrulayın)
`report/README.md` → "Kaynak listesi" (Telea, Bertalmio, Liu, Ronneberger, Wan, Agustsson, Zhang (LPIPS), Wang (SSIM), Breiman).

## Ek A. Kod (en fazla 2–3 sayfa; tam kod notebook ve repo'da)
1. `src/segmentation/losses.py` → `soft_dice`, `CEDiceLoss.forward` (Denklem 1)
2. `src/inpainting/pconv.py` → `PartialConv2d.forward` (Denklem 2)
3. `src/inpainting/classical.py` → `composite` (Denklem 3)
4. `src/selector/labels.py` → `make_labels` (Denklem 4)
5. `src/features/extract.py` → genişlik hesabı (`2·DT − 1`) ve bağlam halkası
6. `src/selector/rule_based.py` → `RuleSelector.fit` (ızgara araması)
