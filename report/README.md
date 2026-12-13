# report/ — Proje raporu

**Sorumlu:** Ortak · **Teslim:** PDF, 13 Aralık 22:00
**Şablon:** Classroom'daki "BİL458 Proje Rapor Şablonu" (.docx). Başlık sırası değiştirilmez.
**Uzunluk:** Kapak ve kaynakça hariç **8–15 sayfa**.

## Klasör
```
report/
├── BIL458_Rapor.docx    # şablondan oluşturulan rapor (ortak düzenleme için Google Docs da olabilir)
├── figures/             # numaralı şekiller (Şekil 1, 2, ...)
└── references.md        # IEEE kaynak listesi (taslak)
```

## Bölüm dağılımı
| # | Bölüm | Uzunluk | Yazan | İçerik |
|---|---|---|---|---|
| 1 | Kapak | — | A | Başlık, ders, isimler, numaralar, tarih |
| 2 | Özet | 200–250 kelime | Ortak (son iş) | Amaç, yöntemler, veri, **temel nicel bulgu** |
| 3 | Giriş | 1–2 s | **A** | Problem (eski fotoğraf arşivleri), literatür (≥ 3 kaynak), yöntem gerekçesi, **hipotez H1/H2** |
| 4 | Yöntem | 2–4 s | **A:** segmentasyon, özellikler, seçici · **B:** Telea, NS, PConv, kayıp | Formüller, **akış diyagramı**, algoritma kutusu, **Big-O tablosu** |
| 5 | Uygulama | 2–4 s | **A:** veri seti, ayrım, hasar sentezi · **B:** eğitim, hiperparametreler, donanım | Lisans, boyut, ön işleme, varsayımlar, kod yapısı |
| 6 | Deneysel Sonuçlar | 1–3 s | **B** (seçici tablolarını A verir) | Tablolar, öğrenme eğrileri, baseline, **ablasyon**, ortalama ± std |
| 7 | Tartışma | 1–2 s | Ortak | Sonuçların anlamı, güçlü/zayıf yönler, **başarısızlık analizi**, alternatiflerle beklenen fark |
| 8 | Test Süreçleri ve Etik | 1 s | **A** | Birim testleri, **veri sızıntısı önlemi**, yanlılık, gizlilik, lisans |
| 9 | Sonuç ve Öneriler | 0.5–1 s | Ortak | Katkılar, sınırlılıklar, gelecek çalışmalar |
| 10 | Kaynakça | — | Ortak | IEEE, metinde [1], [2], ... |

## Big-O tablosu (Yöntem bölümü için taslak)
| Bileşen | Karmaşıklık | Not |
|---|---|---|
| Hasar segmentasyonu (U-Net) | $O(HW\cdot\sum_l C_l^2k^2/4^l)$ | Piksel sayısında doğrusal, GPU |
| Özellik çıkarımı | $O(HW)$ | Bağlı bileşen, mesafe dönüşümü |
| Telea (FMM) | $O(n\log n)$ | n = hasarlı piksel |
| Navier-Stokes | $O(k\cdot n)$ | k = iterasyon |
| PConv U-Net | $O(HW\cdot\sum_l C_{in}C_{out}k^2/4^l)$ | Hasar boyutundan bağımsız |
| RF tahmini | $O(T\cdot d)$ | T ağaç, d derinlik |

## Etik bölümü için notlar
- **Lisans:** DIV2K yalnızca akademik kullanım için serbest
- **Gizlilik:** Demodaki gerçek fotoğraflar kamu malı ya da izinli; yüz içeren fotoğraflar saklanmıyor
- **Yanlılık:** DIV2K çoğunlukla doğa ve şehir sahneleri içeriyor, eski portre fotoğraflarına genellenmeyebilir. Sentetik hasar ile gerçek hasar arasındaki fark ayrıca sınırlılık olarak yazılacak.
- **Kötüye kullanım:** Restorasyon bir "uydurma"dır. Arşiv ya da adli kullanımda orijinal belge her zaman saklanmalı.

## Kaynak listesi (taslak, IEEE)
1. A. Telea, "An image inpainting technique based on the fast marching method," *J. Graphics Tools*, vol. 9, no. 1, pp. 23–34, 2004.
2. M. Bertalmío, A. L. Bertozzi, G. Sapiro, "Navier–Stokes, fluid dynamics, and image and video inpainting," in *Proc. IEEE CVPR*, 2001.
3. G. Liu, F. A. Reda, K. J. Shih, T.-C. Wang, A. Tao, B. Catanzaro, "Image inpainting for irregular holes using partial convolutions," in *Proc. ECCV*, 2018.
4. O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015.
5. Z. Wan et al., "Bringing old photos back to life," in *Proc. IEEE/CVF CVPR*, 2020.
6. E. Agustsson, R. Timofte, "NTIRE 2017 challenge on single image super-resolution: Dataset and study," in *Proc. IEEE CVPRW*, 2017.
7. R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang, "The unreasonable effectiveness of deep features as a perceptual metric," in *Proc. IEEE CVPR*, 2018.
8. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," *IEEE TIP*, vol. 13, no. 4, 2004.
9. L. Breiman, "Random forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.

> Künyeleri (sayfa, cilt) yazmadan önce Google Scholar'dan doğrulayın.

## Yapılacaklar
- [ ] Şablonu indirip `BIL458_Rapor.docx` oluşturma
- [x] Akış diyagramı → `figures/pipeline.png` (matplotlib)
- [ ] Her kişi kendi bölümünün taslağı (Cumartesi akşamı)
- [ ] Tüm tablo ve şekiller numaralı ve metinde atıflı mı?
- [ ] Sayfa sayısı kontrolü (8–15), PDF'e çevirme
