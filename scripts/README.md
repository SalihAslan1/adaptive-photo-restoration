# scripts/ — Komut satırı adımları

**Sorumlu:** Her script'i ilgili modülün sahibi yazar. Script'ler ince tutulur: argümanları okur,
`src/` içindeki fonksiyonları çağırır. Mantık `src/` içinde kalır ki notebook da aynı fonksiyonları kullanabilsin.

Hepsi proje kökünden çalıştırılır: `python scripts/<ad>.py --config configs/default.yaml ...`

| Script | Sorumlu | Ne yapar | Çıktı |
|---|---|---|---|
| `prepare_data.py` | A | `splits.json` + val/test hasarlı kümeleri | `data/processed/{val,test}/` |
| `train_segmentation.py --seed N` | A | Segmentasyon U-Net'i eğitimi | `checkpoints/segmentation/seedN/` |
| `predict_masks.py` | A | Val/test tahmin maskeleri (3 tohum) + Dice/IoU tablosu + öğrenme eğrisi | `pred_mask_seedN.png`, `pred_class_seedN.png`, `results/tables/segmentation.csv` |
| `train_inpainting.py --model {pconv,conv} --seed N` | B | Inpainting ağı eğitimi | `checkpoints/inpainting/{model}/seedN/` |
| `run_benchmark.py --split S --mask-source M` | B | Tüm yöntemleri çalıştırıp metrikleri hesaplar | `results/raw/{S}_{M}.csv` |
| `extract_features.py --split S --mask-source M` | A | Özellik çıkarımı | `results/features_{S}_{M}.csv` |
| `train_selectors.py` | A | Etiketler + kural eşikleri + RF (3 tohum) | `checkpoints/selector/`, `results/tables/selector_*.csv` |
| `evaluate_selectors.py` | A | Test kümesinde sistem karşılaştırması | `results/tables/systems_test.csv` |
| `make_tables.py` | B | Tüm tablolar ve şekiller | `results/tables/`, `report/figures/` |
| `run_all_training.ps1` | Ortak | Gece eğitim kuyruğu (GPU tek ise sırayla) | — |

## Gece eğitim kuyruğu (`run_all_training.ps1`)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_all_training.ps1 -Steps seg          # yalnız segmentasyon
powershell -ExecutionPolicy Bypass -File scripts/run_all_training.ps1 -Steps seg,pconv    # B hazır olunca
```
Koşular sırayla çalışır, çıktılar `results/logs/<ad>.out.txt` dosyasına yazılır, hata veren koşu kuyruğu durdurmaz.
> GPU tek bilgisayardaysa iki kişinin eğitimleri bu kuyrukta sırayla koşar.
> Diğer kişi o sırada CPU işlerine (klasik yöntemler, özellikler) bakar. Yedek olarak Colab kullanılabilir.

## Yapılacaklar
- [ ] Ortak argümanlar: `--config`, `--seed`, `--debug` (debug: 10 örnek, 1 epoch)
- [ ] Her script `--debug` ile 1 dakikada uçtan uca çalışabilmeli
- [x] `run_all_training.ps1`
