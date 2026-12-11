# src/utils/ — Ortak yardımcılar

**Sorumlu:** Ortak. İlk sürümü A yazar (Cuma), B gerektikçe ekler.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `seed.py` | `set_seed(seed)`: `random`, `numpy`, `torch`, `torch.cuda` tohumları + `cudnn.deterministic=True` |
| `config.py` | `load_config(path) -> dict` (YAML okuma) |
| `io.py` | `read_image(path) -> RGB uint8`, `write_image(path, img)`, `read_mask`, `write_mask`. BGR↔RGB dönüşümü yalnızca burada. |
| `timer.py` | `Timer` context manager. CUDA varsa `torch.cuda.synchronize()` çağırır. Süreyi ms olarak döndürür. |
| `viz.py` | `show_grid(images, titles)`: notebook ve rapor için yan yana görselleştirme |

## Yapılacaklar
- [ ] `set_seed` + DataLoader için `worker_init_fn`
- [ ] `load_config`
- [ ] Görüntü/maske I/O (maske PNG olarak, kayıpsız)
- [ ] `Timer` (ısınma turu bu sınıfta değil, benchmark'ta yapılır)
- [ ] `show_grid`
- [ ] Test: `tests/test_utils.py`. Aynı tohumla iki kez üretilen rastgele sayılar aynı olmalı.
