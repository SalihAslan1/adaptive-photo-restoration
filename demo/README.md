# demo/ — Gradio demo

**Sorumlu:** Kişi B · **Bitiş:** iskelet Cumartesi, cila 14–16 Aralık
**PDF kuralı:** Canlı demo ya da kayıtlı demo videosu zorunlu. Çalışmayan demoya puan kesintisi uygulanıyor.

## Akış
1. Kullanıcı bir fotoğraf yükler (ya da hazır örneklerden birini seçer)
2. Görüntü 256'nın katlarına göre yeniden boyutlanır ya da 256'lık karolara bölünür (ör. 512×512)
3. U-Net → **hasar maskesi** (türlere göre renkli bindirme)
4. Özellikler → **seçici** → seçilen algoritma + gerekçesi (ör. "alan %3, genişlik 4 px → Telea")
5. **Restore edilmiş görüntü** + süre
6. İsteğe bağlı: "Tüm yöntemleri karşılaştır" sekmesi, üç yöntemin yan yana çıktısı

## Dosyalar
| Dosya | İçerik |
|---|---|
| `app.py` | Gradio arayüzü (`gr.Blocks`) |
| `pipeline.py` | `restore(image) -> dict(mask, overlay, method, reason, output, time_ms)` |
| `examples/` | 6–8 hazır örnek: 3 sentetik (her şiddetten bir) + 3–4 gerçek eski fotoğraf (telifsiz/kamu malı) |

## Çalıştırma
```powershell
python demo/app.py      # http://127.0.0.1:7860
```

## Yapılacaklar
- [ ] `pipeline.py` (A'nın segmentasyon ve seçicisi + B'nin inpainter'ları)
- [ ] `app.py` arayüzü
- [ ] Örnek görüntüler. Gerçek fotoğraflar kamu malı ya da kendi fotoğraflarımız olmalı (Etik bölümü).
- [ ] **Yedek demo videosu** (1–2 dk, ekran kaydı) → `presentation/demo.mp4`. Canlı demo patlarsa bu oynatılır.
- [ ] Sunum bilgisayarında internet olmadan çalıştığını test etme (LPIPS/VGG ağırlıkları önceden indirilmiş olmalı)
