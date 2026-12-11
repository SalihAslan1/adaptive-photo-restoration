# presentation/ — Sunum

**Sorumlu:** Ortak · **Teslim:** PDF/PPTX, 13 Aralık 22:00 · **Sunum:** 17 veya 24 Aralık (kuraya göre)
**Kurallar:** En fazla **10 slayt**, **15 dk** sunum + 5 dk soru-cevap. **Her iki kişi de söz alır** ve
projenin herhangi bir kısmıyla ilgili soruya cevap verebilmelidir.

## Slayt planı
| # | Slayt | Konuşan | Süre |
|---|---|---|---|
| 1 | Başlık + problem: eski fotoğraflarda hasar türleri | A | 1 dk |
| 2 | Hipotez ve araştırma sorusu (H1, H2) + literatür | A | 1.5 dk |
| 3 | Sistem akışı (pipeline diyagramı) | A | 1.5 dk |
| 4 | Veri: DIV2K, hasar sentezi, ayrım + segmentasyon sonucu (Dice/IoU) | A | 1.5 dk |
| 5 | Restorasyon yöntemleri: Telea, NS, PConv formülü | B | 2 dk |
| 6 | Seçici: özellikler, etiket tanımı (ε), kural + RF | A | 1.5 dk |
| 7 | Sonuçlar: şiddete göre yöntemler + kalite–süre grafiği (H1) | B | 2 dk |
| 8 | Adaptif sistem karşılaştırması + ablasyonlar (H2) | B | 1.5 dk |
| 9 | **Demo** (canlı, yedek video hazır) | B | 1.5 dk |
| 10 | Başarısızlık analizi, sınırlılıklar, sonuç + **görev dağılımı** | A + B | 1 dk |

## Dosyalar
```
presentation/
├── BIL458_Sunum.pptx
├── BIL458_Sunum.pdf     # teslim
└── demo.mp4             # yedek demo videosu (git'e girmez)
```

## Olası sorular (ikimiz de çalışalım)
- Neden sentetik hasar? Gerçek hasara genellenir mi?
- Partial convolution normal konvolüsyondan neden farklı? Maske nasıl güncelleniyor?
- Etiketi neden "yeterli kalitedeki en hızlı yöntem" diye tanımladınız? ε'u değiştirince ne oluyor?
- Veri sızıntısını nasıl önlediniz? RF neden train kümesinde eğitilmedi?
- Tam görüntü PSNR'ı neden yanıltıcı?
- Telea ve NS arasındaki fark nedir? Hangi durumda biri diğerinden iyi?
- Segmentasyon hatası restorasyonu nasıl etkiliyor?

## Yapılacaklar
- [ ] Slayt şablonu ve 10 slaytlık iskelet (Cumartesi)
- [ ] Şekilleri `report/figures/` klasöründen alma (Pazar)
- [ ] PDF'e çevirip teslim (Pazar 20:00)
- [ ] Demo videosu (14–16 Aralık)
- [ ] Süre tutarak en az 2 prova
