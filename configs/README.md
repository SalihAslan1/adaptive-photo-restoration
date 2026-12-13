# configs/ — Ortak ayarlar

**Sorumlu:** Ortak (A + B)

Tüm yollar, tohumlar, eşikler ve hiperparametreler `default.yaml` içinde tutulur. Kodda
sabit sayı yazmak yerine bu dosyadan okuyun:

```python
from src.utils.config import load_config
cfg = load_config("configs/default.yaml")
cfg["seeds"]  # [0, 1, 2]
```

## Kurallar
- Bu dosyayı değiştiren kişi diğerine haber verir, çünkü değişiklik iki kişinin de sonuçlarını etkiler.
- Raporun **Uygulama** bölümündeki hiperparametre tablosu doğrudan bu dosyadan alınır.
- Deneme amaçlı ayarlar için `configs/debug.yaml` gibi ayrı bir dosya açın (ör. 2 epoch, 10 görüntü).

## Yapılacaklar
- [x] `src/utils/config.py` içinde `load_config()` fonksiyonu
- [x] `debug.yaml`: QUICK modu ve hızlı testler için küçültülmüş ayarlar
- [x] Eğitimden sonra epoch sayıları ve LR'ın son değerleriyle güncellenmesi (config gerçekleşenle aynı; Conv ablasyonu `--time-budget-min 20` ile 32 epoch'ta durdu)
