# report/ — Proje raporu

**Sorumlu:** Ortak · **Teslim:** PDF, 13 Aralık 22:00
**Şablon:** hocanın `BIL458_Proje_Rapor_Sablonu.pdf` dosyası. Başlık sırası değiştirilmez.
**Doldurulmuş malzemeler (sayılar, tablolar, algoritma kutusu, Özet taslağı):** [rapor_malzemeleri.md](rapor_malzemeleri.md)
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
| — | Kapak | — | A | Başlık; ekip tablosu (ad, no, **katkı %**); dersi veren; teslim tarihi; notebook/repo bağlantısı |
| — | Özet + Anahtar kelimeler | 200–250 kelime, tek paragraf | Ortak (son iş) | Problem → yöntem → veri → **ana nicel bulgu (x ± y)** → sonuç; kaynak/şekil yok; 3–5 anahtar kelime |
| 1 | Giriş | 1–2 s | **A** | Problem, literatür (≥ 3 kaynak, [1]), güçlü/zayıf yönler, **"Araştırma sorusu:"**, **"Katkılar:"** madde listesi |
| 2 | Yöntem | 2–4 s | **A:** segmentasyon, özellikler, seçici · **B:** Telea, NS, PConv, kayıp | 2.1 Problem tanımı, 2.2 Kayıp (numaralı denklemler), 2.3 Mimari + **Algoritma kutusu**, **Şekil 1 akış diyagramı**, 2.4 **Karmaşıklık: Big-O + parametre + MAC/FLOP + çıkarım süresi** |
| 3 | Uygulama | 2–4 s | **A:** veri seti, ayrım, hasar sentezi · **B:** eğitim, hiperparametreler, donanım | **Tablo 1: Deney düzeneği** (veri, sayılar, çözünürlük, optimizasyon, artırma, donanım, tohumlar) |
| 4 | Deneysel Sonuçlar | 1–3 s | **B** (seçici tablolarını A verir) | **Tablo 2** test sonuçları, **Tablo 3** ablasyon (**Δ sütunu**), **Şekil 2** kayıp eğrileri, **Şekil 3** nitel örnekler |
| 5 | Tartışma | 1–2 s | Ortak | Araştırma sorusuna yanıt, güçlü/zayıf yönler, **en kötü 3–5 örnek ve nedenleri**, genellenebilirlik |
| 6 | Test Süreçleri ve Etik | 1 s | **A** | Birim testleri, **veri sızıntısı önlemi**, lisans, gizlilik, yanlılık |
| 7 | Sonuç ve Öneriler | 0.5–1 s | Ortak | Ana bulgu sayısal, katkılar, sınırlılıklar, somut gelecek çalışma |
| — | Kaynakça | — | Ortak | IEEE, ilk geçiş sırasına göre [1], [2], ... |
| — | Ek A. Kod | ≤ 2–3 s | Ortak | Kritik fonksiyonlar (liste: rapor_malzemeleri.md) |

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
- [ ] Şablondan raporu oluşturma (Word/Google Docs; `rapor_malzemeleri.md`'deki tablolar hazır)
- [x] Akış diyagramı → `figures/pipeline.png` (matplotlib)
- [ ] Her kişi kendi bölümünün taslağı (Cumartesi akşamı)
- [ ] Tüm tablo ve şekiller numaralı ve metinde atıflı mı?
- [ ] Sayfa sayısı kontrolü (8–15), PDF'e çevirme
