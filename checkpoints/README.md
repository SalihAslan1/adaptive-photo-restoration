# checkpoints/ — Model ağırlıkları

**Sorumlu:** Ortak · Dosyalar **git'e girmez**. Ortak Drive klasöründe tutulur: [Drive klasörü](https://drive.google.com/drive/folders/1VjZoLwymcwKR9dXCDCWeZKaVF5rcW5qA)

- [`checkpoints_best.zip`](https://drive.google.com/file/d/1bcuXxr7q48IrLKd3nDvypahCll3RqHKL/view?usp=sharing) (127 MB): 7 `best.pt`; proje köküne açın, `checkpoints/` yerine oturur.
- [`quick_bundle.zip`](https://drive.google.com/file/d/12ag764f03FFoDIDPI4vGUT9pT3Il0pK4/view?usp=sharing) (70 MB): notebook QUICK modu (50 test örneği + tohum-0 checkpoint'leri); notebook kendisi indirir.

## Yapı
```
checkpoints/
├── segmentation/seed{0,1,2}/best.pt        # A
├── inpainting/pconv/seed{0,1,2}/best.pt    # B
└── inpainting/conv/seed0/best.pt           # B (ablasyon, yalnız tohum 0)
```
Seçiciler kaydedilmez: val CSV'lerinden saniyeler içinde yeniden eğitilir (`scripts/evaluate_selectors.py`,
notebook §5). Seçilen eşikler ve hiperparametreler `results/tables/selector_params.csv` içinde.

Drive'daki dosyalar: `checkpoints_best.zip` (7 `best.pt`, klasör yapısıyla; proje köküne açılır) ve
`quick_bundle.zip` (notebook QUICK modu: 50 test örneği + tohum-0 checkpoint'leri, `scripts/make_quick_bundle.py`).

## Her checkpoint'in içeriği
```python
{"model": state_dict, "epoch": int, "val_metric": float, "config": dict, "seed": int, "git_commit": str}
```
`config` ve `git_commit` saklanırsa hangi ayarla eğitildiği sonradan kanıtlanabilir.

## Yapılacaklar
- [x] Drive klasörünü açıp linki buraya ve notebook'a ekleme
- [x] Eğitim bitince ağırlıkları zip'leme (`checkpoints_best.zip`, `quick_bundle.zip`); Drive'a yüklendi
