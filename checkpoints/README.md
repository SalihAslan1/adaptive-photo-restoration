# checkpoints/ — Model ağırlıkları

**Sorumlu:** Ortak · Dosyalar **git'e girmez**. Ortak Drive klasöründe tutulur: _(link buraya)_

## Yapı
```
checkpoints/
├── segmentation/seed{0,1,2}/best.pt        # A
├── inpainting/pconv/seed{0,1,2}/best.pt    # B
├── inpainting/conv/seed{0,1,2}/best.pt     # B (ablasyon)
└── selector/
    ├── rule_based.json                     # A: seçilen eşikler
    └── rf_seed{0,1,2}.joblib               # A
```

## Her checkpoint'in içeriği
```python
{"model": state_dict, "epoch": int, "val_metric": float, "config": dict, "seed": int, "git_commit": str}
```
`config` ve `git_commit` saklanırsa hangi ayarla eğitildiği sonradan kanıtlanabilir.

## Yapılacaklar
- [ ] Drive klasörünü açıp linki buraya ve notebook'a ekleme
- [ ] Eğitim bitince ağırlıkları Drive'a yükleme (ikimiz de erişebilmeliyiz)
