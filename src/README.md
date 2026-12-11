# src/ — Kaynak kod ve arayüz sözleşmeleri

Kod tek bir Python paketi (`src`) olarak yazılır. Notebook ve script'ler buradan içe aktarır:
```python
from src.damage.synth import synthesize_damage
from src.inpainting import get_inpainter
```

| Modül | Sorumlu | Görev |
|---|---|---|
| [utils/](utils/README.md) | Ortak | Tohum, config, görüntü I/O, zamanlayıcı |
| [damage/](damage/README.md) | A | Sentetik hasar üretimi, veri ayrımı, Dataset sınıfları |
| [segmentation/](segmentation/README.md) | A | Hasar segmentasyonu U-Net'i |
| [features/](features/README.md) | A | Maskeden hasar özelliklerinin çıkarımı |
| [selector/](selector/README.md) | A | Kural tabanlı ve Random Forest seçiciler |
| [inpainting/](inpainting/README.md) | B | Telea, NS, PConv U-Net, normal Conv U-Net |
| [evaluation/](evaluation/README.md) | B | Metrikler, benchmark, tablolar ve grafikler |

---

## Arayüz sözleşmeleri

İki kişi bu sözleşmeler sayesinde birbirini beklemeden çalışır. **Değiştirmeden önce konuşun.**

### Görüntü ve maske formatı
| Nesne | Tip | Şekil | Değer aralığı |
|---|---|---|---|
| Görüntü (numpy) | `np.uint8` | `H × W × 3`, **RGB** | 0–255 |
| Binary maske | `np.uint8` | `H × W` | **1 = hasarlı**, 0 = sağlam |
| Sınıf maskesi | `np.uint8` | `H × W` | 0 arka plan, 1 çizik, 2 yırtık, 3 leke, 4 eksik |
| Görüntü (torch) | `float32` | `B × 3 × H × W` | 0–1 |
| Maske (torch, PConv girdisi) | `float32` | `B × 1 × H × W` | **1 = geçerli piksel**, 0 = delik |

> ⚠️ PConv'un kendi içinde maske tersine döner (1 = geçerli). Bu dönüşüm yalnızca
> `src/inpainting/pconv.py` içinde yapılır, dışarıya her zaman "1 = hasarlı" maske verilir.
> OpenCV BGR kullanır: dönüşüm yalnızca `src/utils/io.py` içinde yapılır.

### Fonksiyon imzaları
```python
# A — src/damage/synth.py
synthesize_damage(clean: np.ndarray, rng: np.random.Generator,
                  types: list[str] | None = None, severity: str | None = None
                  ) -> tuple[np.ndarray, np.ndarray, dict]   # (damaged, class_mask, meta)

# A — src/segmentation/predict.py
predict_mask(model, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]  # (binary_mask, class_mask)

# A — src/features/extract.py
extract_features(image: np.ndarray, mask: np.ndarray,
                 class_mask: np.ndarray | None = None) -> dict[str, float]

# A — src/selector/*.py
class Selector:
    def fit(self, features: pd.DataFrame, labels: pd.Series, groups: pd.Series) -> "Selector": ...
    def predict(self, features: pd.DataFrame) -> np.ndarray   # ["telea" | "ns" | "pconv"]

# B — src/inpainting/__init__.py
get_inpainter(name: str, **kwargs) -> Inpainter        # name ∈ {"telea", "ns", "pconv", "conv"}
class Inpainter:
    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray   # birleştirilmiş çıktı

# B — src/evaluation/metrics.py
compute_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]
```

### Dosya formatları
- Veri örnekleri: [data/README.md](../data/README.md)
- Sonuç CSV şeması: [results/README.md](../results/README.md)
