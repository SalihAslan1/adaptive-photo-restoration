# Hasar Türü ve Şiddetine Dayalı Adaptif Fotoğraf Restorasyonu

> BİL458 Bilgisayarlı Görme — Dönem Projesi (2026–2027 Güz)
> Ekip: **Kişi A** — Salih Kerim Aslan (23120205009) · **Kişi B** — Ahmet Emin Çakır (23120205007)  
> Dersi veren: Doç. Dr. Murat GEZER

Çizik, yırtık, leke ve eksik bölge içeren fotoğrafları onarmak için **hasarı tespit eden, hasarın
özelliklerini ölçen ve buna göre en uygun restorasyon algoritmasını otomatik seçen** bir sistem
geliştiriyoruz.

---

## 1. Proje özeti

| | |
|---|---|
| **Veri** | DIV2K (800 train + 100 valid, 2K çözünürlük) + otomatik üretilen sentetik hasarlar |
| **Hasar tespiti** | U-Net segmentasyonu (5 sınıf: arka plan, çizik, yırtık, leke, eksik bölge) |
| **Restorasyon** | OpenCV Telea · OpenCV Navier-Stokes · Partial Convolution U-Net (PyTorch) |
| **Özgün katkı** | Hasar özelliklerine göre yöntem seçen **kural tabanlı** ve **Random Forest** seçiciler |
| **Metrikler** | PSNR, SSIM, LPIPS, Dice, IoU, hasarlı bölgede MAE, işlem süresi — 3 tohum, ortalama ± std |
| **Demo** | Gradio: fotoğraf yükle → hasar maskesi → seçilen algoritma → restore edilmiş görüntü |

### Hipotez
> **H1:** Küçük ve ince hasarlarda klasik yöntemler (Telea/NS), derin öğrenmeye yakın kaliteyi
> çok daha kısa sürede verir. Geniş ve karmaşık hasarlarda ise PConv U-Net belirgin şekilde daha iyidir.
>
> **H2:** Hasar özelliklerine göre yöntem seçen adaptif sistem, kalite–süre ödünleşiminde
> her sabit yöntemden ve rastgele seçimden daha iyidir.

**"Yeterli" kalitenin tanımı:** Bir yöntemin hasarlı bölgedeki LPIPS değeri, o örnekteki en iyi
yöntemin değerinden en fazla ε (varsayılan %5) kötüyse yöntem "yeterli" sayılır. Seçicinin etiketi,
yeterli yöntemler arasından **en hızlı** olanıdır. Etiket yalnızca "en iyi kalite" olsaydı
seçici her yerde PConv'u seçerdi ve hipotez test edilemezdi.

---

## 2. Sistem akışı

```
Temiz DIV2K patch ──► Hasar sentezleyici ──► (hasarlı görüntü X, maske M, temiz GT Y)
                                                     │
Hasarlı görüntü X ──► [1] U-Net segmentasyon ──► tahmin maskesi M̂ + hasar türü
                                                     │
                       [2] Özellik çıkarımı (alan, genişlik, geometri, çevre dokusu)
                                                     │
                       [3] Seçici: Kural tabanlı | Random Forest
                          ┌──────────────┼──────────────┐
                        Telea            NS          PConv U-Net
                          └──────────────┼──────────────┘
                       [4] Birleştirme: Î = M̂ ⊙ Ŷ + (1 − M̂) ⊙ X
                                                     │
                       Değerlendirme: PSNR, SSIM, LPIPS, MAE_hole, süre
```

---

## 3. Klasör yapısı

```
adaptive-photo-restoration/
├── README.md              ← bu dosya: genel bakış, görev dağılımı, yol haritası
├── requirements.txt       ← Python bağımlılıkları (PyTorch hariç, kurulum aşağıda)
├── .gitignore
├── configs/               ← ortak ayarlar (yollar, tohumlar, eşikler, hiperparametreler)   [Ortak]
├── data/                  ← DIV2K ham veri + üretilmiş hasarlı veri (git'e girmez)          [A]
├── src/                   ← tüm kaynak kod (Python paketi)
│   ├── utils/             ← tohum sabitleme, I/O, zamanlayıcı                               [Ortak]
│   ├── damage/            ← sentetik hasar üretimi + veri ayrımı                            [A]
│   ├── segmentation/      ← hasar segmentasyonu U-Net                                       [A]
│   ├── features/          ← maskeden hasar özelliklerinin çıkarımı                          [A]
│   ├── selector/          ← kural tabanlı + Random Forest seçiciler                         [A]
│   ├── inpainting/        ← Telea, NS, PConv U-Net (+ ablasyon için normal Conv U-Net)      [B]
│   └── evaluation/        ← metrikler, benchmark koşucusu, tablolar ve grafikler            [B]
├── scripts/               ← komut satırından çalıştırılan adımlar (veri, eğitim, benchmark) [Ortak]
├── tests/                 ← birim testleri (pytest)                                         [Ortak]
├── notebooks/             ← teslim edilecek tek Jupyter Notebook                            [Ortak]
├── checkpoints/           ← eğitilmiş model ağırlıkları (git'e girmez, Drive'da)            [Ortak]
├── results/               ← ham sonuç CSV'leri, tablolar, şekiller                          [B]
├── demo/                  ← Gradio demo uygulaması                                          [B]
├── report/                ← proje raporu (şablona göre)                                     [Ortak]
└── presentation/          ← sunum (en fazla 10 slayt)                                       [Ortak]
```

Her klasörde, orada yapılacakları, sorumluyu ve girdi/çıktı formatlarını anlatan bir `README.md` var.

---

## 4. Görev dağılımı

İş, iki kişinin birbirini beklemeden çalışabileceği şekilde **bir veri hattı (A)** ve
**bir restorasyon ve değerlendirme hattı (B)** olarak bölündü. Kişiler, [src/README.md](src/README.md)
dosyasındaki **arayüz sözleşmeleri** üzerinden birleşir.

### Kişi A — Veri, Segmentasyon ve Seçici
| İş | Klasör |
|---|---|
| DIV2K indirme, train/val/test ayrımı (kaynak görüntüye göre) | `data/`, `src/damage/` |
| Sentetik hasar üretici (4 tür × 3 şiddet) | `src/damage/` |
| Hasar segmentasyonu U-Net'i, 3 tohumla eğitim, Dice/IoU | `src/segmentation/` |
| Hasar özelliklerinin çıkarımı | `src/features/` |
| Kural tabanlı seçici (eşik araması) + Random Forest seçici | `src/selector/` |
| **Ablasyon:** özellik alt kümelerinin etkisi | `src/selector/` |
| Notebook'un birleştirilmesi ve "Restart & Run All" kontrolü | `notebooks/` |
| **Rapor:** Giriş · Yöntem (segmentasyon, özellikler, seçici) · Uygulama (veri seti) · Test ve Etik | `report/` |

### Kişi B — Restorasyon, Değerlendirme ve Demo
| İş | Klasör |
|---|---|
| Telea ve Navier-Stokes sarmalayıcıları | `src/inpainting/` |
| Partial Convolution U-Net + kayıp fonksiyonu, 3 tohumla eğitim | `src/inpainting/` |
| **Ablasyon:** aynı mimarinin normal konvolüsyonlu sürümü | `src/inpainting/` |
| Metrikler (PSNR, SSIM, LPIPS, MAE_hole, süre) | `src/evaluation/` |
| Benchmark koşucusu: yöntem × veri kümesi × tohum × maske kaynağı | `src/evaluation/` |
| **Ablasyon:** GT maske / tahmin maskesi / genişletilmiş tahmin maskesi | `src/evaluation/` |
| Tablolar, grafikler, şiddete göre analiz, Wilcoxon testi | `results/` |
| Gradio demo + yedek demo videosu | `demo/` |
| **Rapor:** Yöntem (Telea, NS, PConv) · Uygulama (eğitim, hiperparametreler) · Deneysel Sonuçlar | `report/` |

### Ortak
- Rapor: **Özet, Tartışma (başarısızlık analizi dahil), Sonuç ve Öneriler, Kaynakça**
- Sunum: her kişi kendi kısmını anlatır, görev dağılımı slaytı zorunlu ([presentation/README.md](presentation/README.md))
- Birim testleri: her kişi kendi modülünün testlerini yazar

### Bağımlılıklar (kim kimi bekliyor?)
```
A: src/damage (Cuma ~20:00) ──► B: PConv eğitimi ve benchmark'ın GT maskeli ilk koşusu
A: segmentasyon tahmin maskeleri (Cmt sabah) ──► B: tahmin maskeli benchmark
B: val kümesinde benchmark CSV'si (Cmt öğle) ──► A: seçici etiketleri ve RF eğitimi
A: seçicilerin test tahminleri (Cmt akşam) ──► B: adaptif sistem karşılaştırma tablosu
```
B, A'nın segmentasyonunu beklemeden **GT maskelerle** çalışmaya başlar. Tahmin maskeleri gelince
aynı benchmark `--mask-source pred` ile tekrar koşulur.

---

## 5. Yol haritası (teslim: **13 Aralık 2026 Pazar 22:00**)

### Cuma 11 Aralık — Kurulum ve veri
- [x] **Ortak:** repo, ortam kurulumu, `configs/default.yaml` üzerinde anlaşma
- [x] **A:** DIV2K indirme, ayrım, `src/damage` → **~20:00'de push** (B buna bağlı)
- [x] **A:** val/test hasarlı kümelerinin sabit tohumla diske üretilmesi
- [x] **B:** Telea/NS sarmalayıcıları, metrikler, PConv modeli ve kaybı
- [x] **Gece (GPU):** segmentasyon U-Net'i ×3 tohum → PConv U-Net ×3 tohum

### Cumartesi 12 Aralık — Deneyler
- [x] **A:** segmentasyon değerlendirmesi (Dice/IoU), val/test için tahmin maskeleri
- [x] **B:** benchmark: {Telea, NS, PConv} × {val, test} × {gt, pred, pred_dilated} × 3 tohum
- [x] **A:** özellikler, kural eşiği araması, RF (GroupKFold), özellik ablasyonu
- [x] **A + B:** adaptif sistem vs sabit / rastgele / Oracle karşılaştırması (test)
- [x] **B:** şiddete göre tablo + Wilcoxon testi, öğrenme eğrileri
- [x] **Gece (GPU):** normal konvolüsyonlu U-Net ablasyonu
- [ ] **İkimiz:** raporda kendi Yöntem/Uygulama bölümlerinin taslağı

### Pazar 13 Aralık — Rapor, sunum, teslim
- [x] **B:** son tablo ve şekiller, başarısızlık analizi (en kötü 10 örnek)
- [x] **A:** notebook'u birleştirme, `QUICK=True` ile Restart & Run All
- [ ] **İkimiz:** Özet, Tartışma, Sonuç; raporun 8–15 sayfaya sığdırılması
- [ ] **İkimiz:** slaytlar (≤ 10)
- [ ] **20:00:** Classroom'a yükleme (rapor PDF + sunum + .ipynb) — 2 saat pay

### 14–16 Aralık — Sunum hazırlığı
- [ ] **B:** demoyu cilalama + yedek demo videosu
- [ ] **İkimiz:** prova (15 dk), olası soruların listesi

---

## 6. Deney protokolü (değiştirmeden önce konuşun)

| Konu | Karar |
|---|---|
| **Veri ayrımı** | DIV2K train → 700 **train** + 100 **val** · DIV2K valid (100) → **test**. Ayrım **kaynak görüntüye** göre yapılır: aynı fotoğrafın patch'leri farklı kümelere düşmez. |
| **Patch boyutu** | 256 × 256 |
| **Test kümesi** | Hasarlar tek seferlik sabit tohumla (`data_seed=1234`) üretilip diske yazılır. Tüm koşular aynı test kümesini kullanır. |
| **Tohumlar** | `0, 1, 2`: ağların ve RF'nin eğitimini değiştirir. Sonuçlar ortalama ± std olarak verilir. |
| **Seçici eğitimi** | RF ve kural eşikleri **val** kümesindeki çıktılarla eğitilir, train kümesi kullanılmaz (PConv onu ezberledi). CV için `GroupKFold(groups=kaynak_görüntü)`. |
| **Birleştirme** | Tüm yöntemlerde `Î = M ⊙ Ŷ + (1 − M) ⊙ X`. Böylece yöntemler yalnızca hasarlı bölgede ayrışır. |
| **Ana kalite metriği** | Hasarlı bölgede LPIPS ve MAE. Tam görüntü PSNR/SSIM'i de raporlanır. |
| **Süre** | Telea/NS CPU'da. PConv hem GPU hem CPU'da ölçülür (GPU'da ısınma turu + `torch.cuda.synchronize()`). |

### Karşılaştırılan sistemler
| Sistem | Açıklama |
|---|---|
| Hep Telea / Hep NS / Hep PConv | Sabit yöntem baseline'ları |
| Rastgele | Her örnekte rastgele yöntem |
| **Kural tabanlı** | Eşik tabanlı seçici |
| **Random Forest** | Öğrenilmiş seçici |
| Oracle | Her örnekte etiketteki yöntem: ulaşılabilecek üst sınır |

### Ablasyonlar
1. **Hasar özellikleri:** yalnızca alan / alan + genişlik / tüm özellikler (A)
2. **Kısmi evrişim:** PConv U-Net vs aynı mimarinin normal konvolüsyonlu sürümü (B)
3. **Maske doğruluğu:** GT maske vs tahmin maskesi vs genişletilmiş tahmin maskesi (B)

---

## 7. Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch (RTX 4070 Ti SUPER üzerinde doğrulandı: torch 2.11 + CUDA 12.8). Başka kartta: https://pytorch.org
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
**Hazır modeller (eğitimi atlamak için):** [`checkpoints_best.zip`](https://drive.google.com/file/d/1bcuXxr7q48IrLKd3nDvypahCll3RqHKL/view?usp=sharing) dosyasını proje köküne açın
(3 segmentasyon + 3 PConv + 1 Conv `best.pt`). Notebook, QUICK modu için [`quick_bundle.zip`](https://drive.google.com/file/d/12ag764f03FFoDIDPI4vGUT9pT3Il0pK4/view?usp=sharing) paketini
(50 test örneği + tohum-0 modelleri) kendisi indirir. Tam veri DIV2K lisansı gereği paylaşılmaz:
DIV2K indirildikten sonra `python scripts/prepare_data.py` ile aynı tohumlarla birebir yeniden üretilir.

## 8. Çalıştırma sırası

```powershell
python scripts/prepare_data.py                    # ayrım + val/test hasarlı kümeler + eğitim önbelleği
powershell -ExecutionPolicy Bypass -File scripts/run_all_training.ps1 -Steps seg            # U-Net × 3 tohum (~45 dk)
python scripts/predict_masks.py                   # val/test tahmin maskeleri + segmentasyon tablosu
powershell -ExecutionPolicy Bypass -File scripts/run_all_training.ps1 -Steps pconv,conv -ConvSeeds 0 -ConvBudgetMin 20   # (~100 dk)
python scripts/extract_features.py                # results/features_*.csv
powershell -ExecutionPolicy Bypass -File scripts/run_all_benchmarks.ps1                    # CPU süreleri (~24 dk)
python scripts/evaluate_selectors.py              # seçiciler: sistem tablosu, ablasyon, şekiller
python scripts/make_report_tables.py              # yöntem × şiddet, Wilcoxon, ablasyonlar, nitel/başarısızlık şekilleri
python scripts/build_notebook.py --execute        # teslim notebook'u (Restart & Run All)
pytest                                            # 102 test
```
Gerçekleşen eğitimler: segmentasyon 3 × 30 epoch; PConv 3 × 40 epoch (son 8 ince ayar); Conv 1 tohum, 20 dk bütçeyle 32 epoch.
Gradio demosu (`demo/`) teslim sonrasına (sunum) bırakıldı; notebook'un 11. bölümü uçtan uca mini demodur.

---

## 9. Git çalışma kuralları
- `main` her zaman çalışır durumda olmalı. Herkes kendi dalında çalışır: `a/damage`, `a/segmentation`,
  `b/pconv`, `b/benchmark` gibi.
- Birleştirme için Pull Request açılır ve diğer kişi hızlıca göz atar.
- Veri, checkpoint ve büyük çıktılar **git'e girmez** (`.gitignore`). Checkpoint'ler ortak Drive klasöründe tutulur.
- `configs/default.yaml` ve `src/README.md` içindeki arayüzler değişecekse önce diğer kişiye haber verilir.

---

## 10. Teslim öncesi kontrol listesi (PDF §8)
- [ ] Rapor şablondaki başlık sırasında ve 8–15 sayfa
- [ ] Girişte en az 3 bilimsel kaynak, IEEE stilinde
- [ ] Yöntemde matematiksel ifadeler, akış diyagramı ve Big-O analizi
- [x] Notebook "Restart & Run All" ile hatasız çalışıyor, demo gösterilebiliyor
- [x] Train/val/test kümeleri kaynak görüntüye göre ayrıldı, veri sızıntısı yok
- [x] Tohumlar sabit ve raporda yazılı; sonuçlar ≥ 3 koşunun ortalama ± std'si
- [x] Baseline, ablasyon ve başarısızlık analizi var
- [ ] Tüm tablo ve şekiller numaralı ve metinde yorumlanmış
- [ ] Sunum ≤ 10 slayt, 15 dakikaya sığıyor, görev dağılımını içeriyor
- [ ] Üç dosya 13 Aralık 22:00'den önce Classroom'a yüklendi
