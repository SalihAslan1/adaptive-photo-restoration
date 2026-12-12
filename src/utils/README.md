# src/utils/ — Ortak yardımcılar

**Sorumlu:** Ortak. İlk sürümü A yazar (Cuma), B gerektikçe ekler.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `seed.py` | `set_seed(seed)`: `random`, `numpy`, `torch`, `torch.cuda` tohumları + `cudnn.deterministic=True` |
| `config.py` | `load_config(path) -> dict` (YAML okuma) |
| `io.py` | `read_image(path) -> RGB uint8`, `write_image(path, img)`, `read_mask`, `write_mask`. BGR↔RGB dönüşümü yalnızca burada. |
| `timer.py` | `Timer` context manager. CUDA varsa `torch.cuda.synchronize()` çağırır. Süreyi ms olarak döndürür. |
| `viz.py` | `show_grid(images, titles)`: notebook ve rapor için yan yana görselleştirme; `colorize_mask(class_mask)` |

**Kullanım notları**
- `load_config`: `paths` altındaki yolları proje köküne göre mutlak yapar (notebook `notebooks/` içinden de çalışır).
  `base: default.yaml` anahtarı olan config (ör. `configs/debug.yaml`) yalnızca kendi anahtarlarını ezer.
- Tekrarlanabilir DataLoader: `set_seed(s)` + `DataLoader(..., worker_init_fn=worker_init_fn, generator=make_generator(s))`.
- I/O, ASCII olmayan Windows yollarında da çalışır (`np.fromfile` + `cv2.imdecode`).

## Yapılacaklar
- [x] `set_seed` + DataLoader için `worker_init_fn`
- [x] `load_config`
- [x] Görüntü/maske I/O (maske PNG olarak, kayıpsız)
- [x] `Timer` (ısınma turu bu sınıfta değil, benchmark'ta yapılır)
- [x] `show_grid`
- [x] Test: `tests/test_utils.py`. Aynı tohumla iki kez üretilen rastgele sayılar aynı olmalı.
