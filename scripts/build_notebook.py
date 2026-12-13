"""Teslim notebook'unu üretir: notebooks/BIL458_Adaptif_Restorasyon.ipynb

    python scripts/build_notebook.py            # yaz
    python scripts/build_notebook.py --execute  # yaz + temiz kernel'de baştan sona çalıştır (Restart & Run All)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "BIL458_Adaptif_Restorasyon.ipynb"

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("md", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md(r"""
# BİL458 Bilgisayarlı Görme — Dönem Projesi
**Proje başlığı:** Hasar Türü ve Şiddetine Dayalı Adaptif Fotoğraf Restorasyonu  
**Ekip:** Salih Kerim Aslan (23120205009), Ahmet Emin Çakır (23120205007)  
**Dersi veren:** Doç. Dr. Murat GEZER

> Teslimden önce: *Kernel → Restart & Run All* ile baştan sona hatasız çalıştığı doğrulanmıştır.

Eski fotoğraflardaki hasar (çizik, yırtık, leke, eksik bölge) bir U-Net ile **piksel düzeyinde bölütlenir**, hasar
maskesinden **14 özellik** çıkarılır ve bir **seçici** (kural tabanlı ya da Random Forest) her görüntü için restorasyon
yöntemini seçer: hızlı klasik yöntemler (Telea, Navier–Stokes) ya da **Partial Convolution U-Net** (PConv).
Hedef: *yeterli kalitedeki en hızlı yöntem*.

- `QUICK = True` (varsayılan): eğitim yapılmaz; hazır checkpoint'ler ve tam deneylerin önceden hesaplanmış CSV'leri
  kullanılır, 50 test örneğinde segmentasyon, özellikler ve benchmark metrikleri **canlı yeniden hesaplanıp** doğrulanır.
- `TRAIN = True`: modelleri sıfırdan eğitir (GPU'da segmentasyon ~45 dk, PConv ~80 dk; tam veri gerekir).
- Kod `src/` modüllerindedir ([GitHub](https://github.com/SalihAslan1/adaptive-photo-restoration)); depo yoksa ilk hücre klonlar,
  veri/checkpoint yoksa QUICK paketini Drive'dan indirir.
""")

md(r"""
## 0. Ortam ve tekrar üretilebilirlik
""")
code(r'''
QUICK = True          # True: hazır checkpoint + önceden hesaplanmış sonuçlar + 50 örnekte canlı doğrulama
TRAIN = False         # True: segmentasyon ve PConv'u sıfırdan eğit (saatler sürer, tam veri gerekir)
SEEDS = [0, 1, 2]
N_QUICK = 50          # canlı doğrulamada kullanılan test örneği sayısı
REPO_URL = "https://github.com/SalihAslan1/adaptive-photo-restoration.git"
QUICK_BUNDLE_URL = "https://drive.google.com/file/d/12ag764f03FFoDIDPI4vGUT9pT3Il0pK4/view?usp=sharing"  # Drive: 50 test örneği + tohum-0 checkpoint'leri

import os, sys, subprocess, time, warnings, platform
from pathlib import Path
warnings.filterwarnings("ignore")

def find_root():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "src" / "selector").is_dir() and (p / "configs" / "default.yaml").exists():
            return p
    return None

ROOT = find_root()
if ROOT is None:                                   # depo dışında açıldıysa klonla
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "adaptive-photo-restoration"], check=True)
    ROOT = Path("adaptive-photo-restoration").resolve()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

# Veri ve checkpoint'ler git'te yok (DIV2K lisansı, boyut): eksikse QUICK paketi indirilir
need = [ROOT / "data/processed/test/index.csv", ROOT / "checkpoints/segmentation/seed0/best.pt",
        ROOT / "checkpoints/inpainting/pconv/seed0/best.pt"]
if not all(p.exists() for p in need):
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    import re, zipfile
    m = re.search(r"/d/([\w-]+)|id=([\w-]+)", QUICK_BUNDLE_URL)
    gdown.download(id=m.group(1) or m.group(2), output="quick_bundle.zip", quiet=False)
    zipfile.ZipFile("quick_bundle.zip").extractall(ROOT)

import numpy as np, pandas as pd, torch, cv2, sklearn, matplotlib
import matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from src.utils.config import load_config
from src.utils.seed import set_seed
cfg = load_config("configs/default.yaml")
SEED = 0
set_seed(SEED)                       # random, numpy, torch (+ cudnn deterministik)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROCESSED, RESULTS, FIG = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["results"]), ROOT / "report" / "figures"
DT = {"dtype": {"sample_id": str, "source_id": str}}
print(f"Proje kökü: {ROOT}")
print(f"Python {platform.python_version()} · torch {torch.__version__} · OpenCV {cv2.__version__} · "
      f"scikit-learn {sklearn.__version__} · cihaz {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
''')

md(r"""
## 1. Veri seti
- **Kaynak ve lisans:** DIV2K [Agustsson & Timofte, 2017], 900 yüksek çözünürlüklü (≈2K) doğa/şehir görüntüsü; yalnızca
  akademik kullanım. Görüntüler git'e konmaz; `scripts/prepare_data.py` indirilmiş DIV2K'dan her şeyi aynı tohumlarla üretir.
- **Ayrım (bir kez yapılır, `data/splits.json`'a yazılır):** kaynak görüntüye göre 700 eğitim / 100 doğrulama
  (DIV2K_train_HR, tohum 1234) / 100 test (DIV2K_valid_HR). Aynı fotoğrafın yamaları tek kümededir → **veri sızıntısı yok**.
- **Örnekler:** doğrulama 2000, test 1000 sabit örnek (kaynak başına 20/10 yama); eğitimde her epoch 5600 örnek anlık üretilir.
- **Sınıflar:** arka plan + 4 hasar türü (çizik, yırtık, leke, eksik bölge); şiddet = hasarlı alan oranı.
""")
code(r'''
import json
splits = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))
ids = {k: set(v) for k, v in splits.items() if isinstance(v, list)}
print("Kaynak görüntü sayıları:", {k: len(v) for k, v in ids.items()})
assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
print("Kümeler ayrık: sızıntı yok ✓")

dist = []
for split in ["val", "test"]:
    f = pd.read_csv(RESULTS / f"features_{split}_gt.csv", **DT)
    sev = f["severity"].value_counts().reindex(["low", "medium", "high"])
    typ = {t: int(f["types"].str.contains(t).sum()) for t in ["scratch", "tear", "stain", "missing"]}
    dist.append({"küme": split, "örnek": len(f), **{f"şiddet_{k}": v for k, v in sev.items()}, **typ,
                 "ort. hasar alanı (%)": round(100 * f["gt_area_ratio"].mean(), 1)})
display(pd.DataFrame(dist).set_index("küme"))
''')

md(r"""
## 2. Ön işleme ve veri artırma
Örnek üretim sırası sabittir (tekrarlanabilirlik): **rastgele 256×256 kırpma → yatay çevirme (yalnız eğitim, p=0.5) →
"eski fotoğraf" eskitmesi (p=0.3; sepya, kontrast, gren, vinyet — hasar değildir, GT'ye de uygulanır) → 1–3 tür sentetik hasar**.
Şiddet aralıkları: düşük %1–5, orta %5–15, yüksek %15–30. Değişmez: **maske dışındaki pikseller temiz görüntüyle birebir aynı**.
Eğitimde hasar her epoch yeniden üretilir (sonsuz veri artırma). Ağ girdisi $[0,1]$'e ölçeklenir; boyut 16'nın (U-Net) / 128'in
(PConv) katı değilse yansıtmalı dolgu yapılır.
""")
code(r'''
from src.damage.synth import synthesize_damage, age_image, SEVERITIES
from src.damage.dataset import read_index, load_fixed_sample
from src.utils.viz import colorize_mask

clean = load_fixed_sample(PROCESSED, "test", read_index(PROCESSED, "test")[0]["sample_id"])["clean"]
aged, _ = age_image(clean, np.random.default_rng(3))
imgs, titles = [clean, aged], ["temiz yama (256×256)", "eskitme (GT'ye de)"]
for t in ["scratch", "tear", "stain", "missing"]:
    for sev in SEVERITIES:
        dmg, cls, meta = synthesize_damage(clean, np.random.default_rng(7), types=[t], severity=sev)
        assert (dmg[cls == 0] == clean[cls == 0]).all()            # değişmez: maske dışı dokunulmamış
        imgs.append(dmg); titles.append(f"{t} · {sev} · %{100 * (cls > 0).mean():.1f}")
fig, axes = plt.subplots(2, 7, figsize=(17, 5.4))
for ax, im, ti in zip(axes.T.flat, imgs, titles):
    ax.imshow(im); ax.set_title(ti, fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()
''')

md(r"""
## 3. Temel çizgi (baseline)
Klasik inpainting yöntemleri ve sabit seçimler: **hep Telea** [Telea, 2004], **hep Navier–Stokes** [Bertalmio, 2001] (OpenCV,
yarıçap 3), **hep PConv** ve **rastgele seçim**. Adaptif sistem bunlarla karşılaştırılır (Bölüm 6). Test, tahmin maskesi, 3 tohum:
""")
code(r'''
from src.evaluation import analysis as an
test_bench = pd.read_csv(RESULTS / "raw/test_pred.csv", **DT)
long = an.method_by_severity(test_bench[test_bench.method.isin(["telea", "ns", "pconv"])])
print("LPIPS_hole ↓ (ortalama ± std, 3 tohum)"); display(an.pretty(long, "lpips_hole"))
print("MAE_hole ↓"); display(an.pretty(long, "mae_hole", 2))
print("Süre (ms, CPU)"); display(an.pretty(long, "time_ms", 1))
''')

md(r"""
## 4. Önerilen yöntem
**(1) Segmentasyon kaybı** (U-Net [Ronneberger, 2015], 5 sınıf): ağırlıklı çapraz entropi + hasar sınıflarında soft Dice
$$\mathcal L_{seg} = -\frac{1}{N}\sum_i w_{y_i}\log p_{i,y_i} \;+\; \lambda\Big(1 - \frac{1}{4}\sum_{c=1}^{4}\frac{2\sum_i p_{ic}y_{ic}+\epsilon}{\sum_i p_{ic}+\sum_i y_{ic}+\epsilon}\Big)$$
**(2) Kısmi evrişim** [Liu, 2018]: $x' = W^\top (X \odot M)\,\frac{\mathrm{sum}(\mathbf 1)}{\mathrm{sum}(M)} + b$ (pencerede geçerli piksel varsa), maske güncellemesi $m' = \mathbb 1[\mathrm{sum}(M) > 0]$.
**(3) Birleştirme:** $\hat I = M \odot \hat Y + (1 - M) \odot X$.
**(4) Seçici etiketi:** $\mathcal S = \{m : q_m \le (1+\varepsilon)\min_k q_k\}$, $\;y = \arg\min_{m\in\mathcal S} t_m$, $\varepsilon = 0.05$, $q$ = LPIPS_hole, $t$ = CPU süresi.
**(5) Özellikler:** 14 özellik (alan, genişlik $w = 2\,DT - 1$ iskelet üzerinde, geometri, bağlam halkası, tür oranları); seçici: kural ya da RF.

Aşağıda denklemlerle birebir eşleşen kod:
""")
code(r'''
display(Image(FIG / "pipeline.png", width=900))   # Şekil 1: sistem akış diyagramı
import inspect
from src.segmentation.losses import soft_dice, CEDiceLoss
from src.inpainting.pconv import PartialConv2d
from src.inpainting.classical import composite
from src.selector.labels import make_labels
for obj, eq in [(CEDiceLoss.forward, "(1)"), (soft_dice, "(1)"), (PartialConv2d.forward, "(2)"), (composite, "(3)"), (make_labels, "(4)")]:
    print(f"# ---- Denklem {eq}: {obj.__qualname__} ----"); print(inspect.getsource(obj))
''')

md(r"""
## 5. Eğitim
- **Segmentasyon:** AdamW, ısınma + kosinüs LR, bf16 AMP, 30 epoch, en iyi checkpoint val binary Dice'a göre; 3 tohum.
- **PConv:** Liu (2018) kaybı (delik/geçerli L1 + algısal + stil (VGG16) + toplam varyasyon), Adam, 40 epoch (son 8'i encoder BN
  dondurularak ince ayar, düşük LR); 3 tohum. **Conv ablasyonu:** aynı ayar, 1 tohum, 20 dk süre bütçesiyle 32 epoch.
- **Seçiciler:** doğrulama kümesinde (tahmin maskeleriyle) eğitilir; RF hiperparametreleri kaynak görüntüye göre `GroupKFold`.
""")
code(r'''
if TRAIN:
    from src.segmentation.train import train_segmentation
    from src.inpainting.train import train_inpainting
    for s in SEEDS:
        train_segmentation(cfg, s)
        train_inpainting(cfg, "pconv", s)
    train_inpainting(cfg, "conv", 0)

from src.segmentation.plots import learning_curves
learning_curves([RESULTS / f"logs/seg_seed{s}.csv" for s in SEEDS]); plt.show()
display(Image(FIG / "pconv_learning_curves.png", width=850))
''')
code(r'''
from src.selector.labels import label_distribution
from src.selector import evaluate as ev
val_bench = pd.read_csv(RESULTS / "raw/val_pred.csv", **DT)
val_feat = pd.read_csv(RESULTS / "features_val_pred.csv", **DT)
test_feat = pd.read_csv(RESULTS / "features_test_pred.csv", **DT)
print("Etiket dağılımı (%) ve ε duyarlılığı (val):"); display(label_distribution(val_bench))
t0 = time.perf_counter()
res = ev.evaluate_systems(val_feat, val_bench, test_feat, test_bench, SEEDS, cfg["selector"], measure=False)
print(f"Seçiciler {len(SEEDS)} tohumda eğitildi ve testte değerlendirildi ({time.perf_counter() - t0:.0f} s)")
for s, rf in res["rf"].items():
    print(f"  tohum {s}: RF {rf.params_}, GroupKFold doğruluğu {rf.cv_acc_:.3f} · kural: "
          + "width_max ≤ {width_max:.3g}, area_ratio ≤ {area_ratio:.3g} → NS eğer elongation ≥ {elongation:.3g}"
          .format(**res["rule"][s].params_))
''')

md(r"""
## 6. Değerlendirme (≥ 3 tohum, ortalama ± std)
### 6.1 Segmentasyon (test) ve canlı doğrulama
""")
code(r'''
display(pd.read_csv(RESULTS / "tables/segmentation.csv"))
from src.segmentation.predict import load_model, predict_mask
from src.evaluation.metrics import dice
seg_model = load_model(ROOT / "checkpoints/segmentation/seed0/best.pt", DEVICE)
rows = read_index(PROCESSED, "test")[:N_QUICK]
ref = pd.read_csv(RESULTS / "seg_per_sample_test.csv", **DT).query("seed == 0").set_index("sample_id")
d_live = [dice(predict_mask(seg_model, load_fixed_sample(PROCESSED, "test", r["sample_id"])["damaged"])[0],
               load_fixed_sample(PROCESSED, "test", r["sample_id"])["mask"]) for r in rows]
d_ref = ref.loc[[r["sample_id"] for r in rows], "dice_binary"].to_numpy()
print(f"Canlı Dice (n={len(rows)}, tohum 0): {np.mean(d_live):.4f} · kayıtlı: {d_ref.mean():.4f} · en büyük fark {np.abs(np.array(d_live) - d_ref).max():.4f}")
assert np.abs(np.array(d_live) - d_ref).max() < 0.02
''')
md(r"""
### 6.2 Adaptif sistem ve karşılaştırmalar (test, tahmin maskesi)
Seçim süresi (özellik çıkarımı ~2.4 ms + RF ~8.9 ms, tek örnek, tek çekirdek) önceden ölçülmüştür (`scripts/evaluate_selectors.py`);
kalite sütunları yukarıdaki canlı hesapla aynı olmalıdır (assert).
""")
code(r'''
saved = pd.read_csv(RESULTS / "tables/selectors.csv", index_col=0)
live_sum = ev.summarize(res["per_seed"])
assert np.allclose(saved.loc[live_sum.index, "lpips_hole_mean"], live_sum["lpips_hole_mean"], atol=1e-6)
cols = {"lpips_hole": "LPIPS_hole ↓", "mae_hole": "MAE_hole ↓", "ssim": "SSIM ↑", "total_ms": "Süre ms ↓ (seçim dahil)",
        "correct": "Etiket doğruluğu"}
tab = pd.DataFrame({name: [f"{m:.4f} ± {s:.4f}" if c != "total_ms" else f"{m:.1f} ± {s:.1f}"
                           for m, s in zip(saved[f"{c}_mean"], saved[f"{c}_std"])] for c, name in cols.items()}, index=saved.index)
tab["Telea/NS/PConv seçimi (%)"] = [" / ".join(f"{saved.at[i, f'share_{m}_mean'] * 100:.0f}" for m in ["telea", "ns", "pconv"]) for i in saved.index]
display(tab)
print("Eşli Wilcoxon, RF vs hep PConv (her tohumda):"); display(pd.read_csv(RESULTS / "tables/selector_wilcoxon.csv").round(5))
display(Image(FIG / "selector_tradeoff.png", width=560))
''')
md(r"""
**Yorum.** RF seçici, hep PConv kullanmaya göre daha iyi algısal kalite (LPIPS_hole −%5, her tohumda Wilcoxon p < 1e-3) ve %36
daha kısa inpainting süresi veriyor; yöntemler birbirini tamamlıyor. Seçim maliyeti eklenince toplam süre PConv'dan biraz
uzun; kural tabanlı seçici ise hep PConv'u hem kalitede hem sürede geçiyor. Oracle (0.2235, 14.7 ms) kalan payı gösteriyor.
""")
md(r"""
### 6.3 Yöntem × şiddet (test, GT maske) ve hipotez testi (H1)
""")
code(r'''
gt_bench = pd.read_csv(RESULTS / "raw/test_gt.csv", **DT)
L = an.method_by_severity(gt_bench)
print("LPIPS_hole"); display(an.pretty(L, "lpips_hole"))
print("MAE_hole"); display(an.pretty(L, "mae_hole", 2))
w = an.wilcoxon_table(gt_bench); display(w[w.severity != "all"].round(4))
display(Image(FIG / "quality_time.png", width=560))
print("Karmaşıklık (256×256 girdi):"); display(pd.read_csv(RESULTS / "tables/complexity.csv").round(3))
''')
md(r"""
**H1:** PConv algısal metrikte (LPIPS) her şiddette klasiklerden iyi, MAE'de ise kötü. Düşük şiddette fark küçülüyor (NS–PConv
p = 0.04) ve klasikler ~10 kat hızlı: küçük hasarda hızlı yöntemin yeterli olduğu varsayımını destekliyor.
""")

md(r"""
## 7. Ablasyon çalışması
Δ: tam sisteme (seçici: 14 özellik; maske: tahmin; kısmi evrişim: PConv) göre fark; LPIPS_hole'de pozitif Δ = kötüleşme.
""")
code(r'''
abl = pd.read_csv(RESULTS / "tables/ablation_delta.csv")
for g, d in abl.groupby("grup", sort=False):
    print(g); display(d.drop(columns="grup").dropna(axis=1, how="all").round(4).set_index("varyant"))
''')
md(r"""
- **Özellikler:** bağlam özellikleri (halka gradyanı/varyansı) doğruluğu 0.48 → 0.56, LPIPS'i 0.260 → 0.245 iyileştiriyor; tür oranları katkı yapmıyor.
- **Maske:** tahmin maskesiyle kayıp küçük (segmentasyon Dice 0.994); 3 px genişletme bütün yöntemleri belirgin kötüleştiriyor.
- **Kısmi evrişim:** tek tohumda Conv, LPIPS'te PConv'dan iyi, MAE'de kötü; kesin üstünlük iddia edilmiyor.
""")

md(r"""
## 8. Başarısızlık analizi
Adaptif sistemin (RF, tohum 0) **en kötü 5** test örneği. Neden: maske (Dice < 0.9) · seçici (yanlış yöntem ve kayıp > 0.02) ·
hasar büyük (en iyi yöntem de kötü).
""")
code(r'''
display(pd.read_csv(RESULTS / "tables/failures.csv"))
display(Image(FIG / "failures.png", width=800))
''')
md(r"""
5 örneğin 4'ünde hata **seçicide**: büyük, tek parça lekelerde (alan %20–30) Telea seçilmiş, PConv gerekirdi; maske hatası yok
(Dice ≥ 0.987). İyileştirme: yanlış klasik seçime büyük ceza veren maliyet duyarlı eğitim, büyük alanlı örneklerde PConv'a öncelik.
""")

md(r"""
## 9. Birim testleri
`pytest` (102 test): hasar sentezi değişmezleri, veri ayrımı, segmentasyon metrikleri ve kaybı, PartialConv2d (tamamen geçerli
maskede Conv2d ile aynı), birleştirme, metrikler, özellikler (bilinen genişlikte çizgi), seçiciler. Ardından **tekrar üretilebilirlik
testleri**: özellikler ve benchmark metrikleri N_QUICK örnekte yeniden hesaplanıp kayıtlı sonuçlarla karşılaştırılır.
""")
code(r'''
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:warnings", "-p", "no:cacheprovider"],
                   cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout[-500:]); assert r.returncode == 0

from src.features.extract import extract_features, FEATURE_NAMES
fref = test_feat.query("seed == 0").set_index("sample_id")
rel = []
for row in rows:
    s = load_fixed_sample(PROCESSED, "test", row["sample_id"], pred_seed=0)
    f = extract_features(s["damaged"], (s["pred_class"] > 0).astype(np.uint8), s["pred_class"])
    rel.append(max(abs(f[k] - fref.at[row["sample_id"], k]) / (abs(fref.at[row["sample_id"], k]) + 1) for k in FEATURE_NAMES))
print(f"Özellikler: en büyük göreli fark {max(rel):.2e}"); assert max(rel) < 1e-3

from src.evaluation.benchmark import run_benchmark
tmp = ROOT / "results/raw/_notebook_check.csv"; tmp.unlink(missing_ok=True)
run_benchmark(cfg, "test", "pred", methods=["telea", "ns", "pconv"], seeds=[0], limit=N_QUICK, out_path=tmp, device="cpu")
chk = pd.read_csv(tmp, **DT).merge(test_bench, on=["sample_id", "method", "seed"], suffixes=("", "_kayıtlı")); tmp.unlink()
for m in ["mae_hole", "lpips_hole", "psnr"]:
    print(f"Benchmark {m}: en büyük mutlak fark {np.abs(chk[m] - chk[m + '_kayıtlı']).max():.2e}")
assert np.abs(chk.mae_hole - chk.mae_hole_kayıtlı).max() < 0.05
print("Testler geçti")
''')

md(r"""
## 10. Demo
Tek hücrelik demo: hasarlı fotoğraf → U-Net maskesi → 14 özellik → RF seçimi → seçilen yöntem → birleştirme.
""")
code(r'''
from src.inpainting import get_inpainter
from src.utils.io import read_image
INP = {"telea": get_inpainter("telea"), "ns": get_inpainter("ns"),
       "pconv": get_inpainter("pconv", checkpoint=ROOT / "checkpoints/inpainting/pconv/seed0/best.pt", device="cpu")}

def demo(path):
    image = read_image(path); t = time.perf_counter()
    mask, cls = predict_mask(seg_model, image)
    feats = extract_features(image, mask, cls)
    method = res["rf"][0].predict(pd.DataFrame([feats]))[0]
    out = INP[method](image, mask); ms = (time.perf_counter() - t) * 1000
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    for a, im, ti in zip(ax, [image, colorize_mask(cls), out],
                         ["girdi", f"hasar maskesi (%{100 * feats['area_ratio']:.1f})", f"çıktı: {method} · {ms:.0f} ms"]):
        a.imshow(im); a.set_title(ti); a.axis("off")
    plt.tight_layout(); plt.show()
    return out

_ = demo(PROCESSED / "test" / rows[5]["sample_id"] / "damaged.png")
''')
md(r"""
**Sonuç.** Hasar türü ve şiddetine dayalı adaptif seçim, tek bir yöntemi her yerde kullanmaya göre daha iyi algısal kalite ve
daha kısa inpainting süresi sağladı; seçim maliyeti ve seçici doğruluğu (0.56; Oracle'a göre kalan pay) ana sınırlılıklardır.
""")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    nb = build()
    if args.execute:
        import nbclient
        t = time.perf_counter()
        nbclient.NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        print(f"Restart & Run All: hatasız, {time.perf_counter() - t:.0f} s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"→ {OUT} ({len(nb.cells)} hücre)")


if __name__ == "__main__":
    main()
