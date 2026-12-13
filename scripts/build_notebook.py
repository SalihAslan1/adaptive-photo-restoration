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
# Hasar Türü ve Şiddetine Dayalı Adaptif Fotoğraf Restorasyonu
**BİL458 Bilgisayarlı Görü, Dönem Projesi**

Eski fotoğraflardaki hasar (çizik, yırtık, leke, eksik bölge) önce bir U-Net ile **piksel düzeyinde bölütlenir**,
hasar maskesinden **14 geometrik/bağlamsal özellik** çıkarılır ve bir **seçici** (kural tabanlı ya da Random Forest)
her görüntü için en uygun restorasyon yöntemini seçer: hızlı klasik yöntemler (Telea, Navier–Stokes) ya da
öğrenilmiş **Partial Convolution U-Net** (PConv). Hedef: *yeterli kalitedeki en hızlı yöntem*.

**Bu notebook nasıl çalışır?**
- `QUICK = True` (varsayılan): eğitimler yapılmaz; hazır checkpoint'ler ve tam deneylerin önceden hesaplanmış
  CSV'leri kullanılır. Ayrıca 50 test örneğinde segmentasyon, özellik çıkarımı, inpainting ve metrikler **canlı
  olarak yeniden hesaplanıp** kayıtlı sonuçlarla karşılaştırılır. Süre: birkaç dakika.
- `TRAIN = True`: modelleri sıfırdan eğitir (GPU'da segmentasyon ~45 dk, PConv ~80 dk; tam veri gerekir).
- Kod `src/` modüllerindedir (GitHub deposu); bu notebook onları çağırır. Depo bulunamazsa ilk hücre klonlar.
""")

md(r"""
## 1. Kurulum: bayraklar, depo, tohum sabitleme
""")
code(r'''
QUICK = True          # True: hazır checkpoint + önceden hesaplanmış sonuçlar + 50 örnekte canlı doğrulama
TRAIN = False         # True: segmentasyon ve PConv'u sıfırdan eğit (saatler sürer, tam veri gerekir)
SEEDS = [0, 1, 2]
N_QUICK = 50          # canlı doğrulamada kullanılan test örneği sayısı
REPO_URL = "https://github.com/SalihAslan1/adaptive-photo-restoration.git"
QUICK_BUNDLE_URL = "https://drive.google.com/file/d/12ag764f03FFoDIDPI4vGUT9pT3Il0pK4/view?usp=sharing"  # Drive: 50 test örneği + tohum-0 checkpoint'leri (scripts/make_quick_bundle.py)

import os, sys, subprocess, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

def find_root() -> Path | None:
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "src" / "selector").is_dir() and (p / "configs" / "default.yaml").exists():
            return p
    return None

ROOT = find_root()
if ROOT is None:                                   # depo dışında açıldıysa klonla
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "adaptive-photo-restoration"], check=True)
    ROOT = Path("adaptive-photo-restoration").resolve()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
print("Proje kökü:", ROOT)
''')
code(r'''
# Veri ve checkpoint'ler (git'te yok: DIV2K lisansı ve boyut). Eksikse QUICK paketi indirilir.
need = [ROOT / "data/processed/test/index.csv", ROOT / "checkpoints/segmentation/seed0/best.pt",
        ROOT / "checkpoints/inpainting/pconv/seed0/best.pt"]
if not all(p.exists() for p in need):
    if not QUICK_BUNDLE_URL:
        raise FileNotFoundError("Veri/checkpoint yok. QUICK_BUNDLE_URL'e Drive linkini yazın ya da "
                                "README'deki adımlarla veriyi hazırlayın (scripts/prepare_data.py).")
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    import re, zipfile
    file_id = re.search(r"/d/([\w-]+)|id=([\w-]+)", QUICK_BUNDLE_URL)
    file_id = file_id.group(1) or file_id.group(2)
    gdown.download(id=file_id, output="quick_bundle.zip", quiet=False)
    zipfile.ZipFile("quick_bundle.zip").extractall(ROOT)
print("Veri ve checkpoint'ler hazır.")
''')
code(r'''
import numpy as np, pandas as pd, torch, cv2, sklearn, matplotlib
import matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

from src.utils.config import load_config
from src.utils.seed import set_seed
cfg = load_config("configs/default.yaml")
set_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROCESSED, RESULTS, FIG = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["results"]), ROOT / "report" / "figures"
DT = {"dtype": {"sample_id": str, "source_id": str}}
print(f"Python {sys.version.split()[0]} · torch {torch.__version__} · OpenCV {cv2.__version__} · "
      f"scikit-learn {sklearn.__version__} · cihaz {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
''')

md(r"""
## 2. Veri: DIV2K ve sentetik hasar
- **Kaynak:** DIV2K (900 yüksek çözünürlüklü görüntü). Ayrım **kaynak görüntüye göre**: 700 eğitim / 100 doğrulama
  (DIV2K_train_HR, tohum 1234) / 100 test (DIV2K_valid_HR). Aynı fotoğrafın yamaları iki kümeye düşmez.
- **Örnek:** 256×256 yama → olasılık 0.3 ile "eski fotoğraf" eskitmesi (GT'ye de uygulanır) → 1–3 hasar türü.
- **Hasar türleri ve şiddet:** çizik, yırtık, leke, eksik bölge; şiddet = hasarlı alan oranı
  (düşük %1–5, orta %5–15, yüksek %15–30). Maske dışındaki pikseller temiz görüntüyle birebir aynıdır.
- **Doğrulama/test:** sabit örnekler diskte (val 2000, test 1000); eğitim örnekleri her epoch'ta anlık üretilir.
""")
code(r'''
import json
from src.damage.synth import synthesize_damage, SEVERITIES
from src.damage.dataset import read_index, load_fixed_sample
from src.utils.viz import colorize_mask

splits = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))
print({k: len(v) for k, v in splits.items() if isinstance(v, list)})

# Canlı hasar sentezi: bir test görüntüsüne her tür × şiddet
clean = load_fixed_sample(PROCESSED, "test", read_index(PROCESSED, "test")[0]["sample_id"])["clean"]
imgs, titles = [], []
for t in ["scratch", "tear", "stain", "missing"]:
    for sev in SEVERITIES:
        dmg, cls, meta = synthesize_damage(clean, np.random.default_rng(7), types=[t], severity=sev)
        assert (dmg[cls == 0] == clean[cls == 0]).all()            # değişmez: maske dışı dokunulmamış
        imgs.append(dmg); titles.append(f"{t} · {sev} · %{100 * (cls > 0).mean():.1f}")
fig, axes = plt.subplots(4, 3, figsize=(8, 10.5))
for ax, im, ti in zip(axes.flat, imgs, titles):
    ax.imshow(im); ax.set_title(ti, fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()
''')

md(r"""
## 3. Hasar segmentasyonu (U-Net, 5 sınıf)
- **Model:** U-Net (4 seviye, taban 32 kanal, 3.35 M parametre), çıktı: arka plan + 4 hasar türü.
- **Kayıp:** ağırlıklı çapraz entropi + soft Dice (hasar sınıfları). AdamW, ısınma + kosinüs LR, bf16 AMP, 30 epoch.
- **Seçim:** en iyi checkpoint val binary Dice'a göre. 3 tohum (0, 1, 2).
- **Karmaşıklık:** ileri geçiş $O(H \cdot W \cdot \sum_\ell C_\ell^2 k^2)$, görüntü boyutunda doğrusal.
""")
code(r'''
if TRAIN:
    from src.segmentation.train import train_segmentation
    for s in SEEDS:
        train_segmentation(cfg, s)

from src.segmentation.plots import learning_curves
learning_curves([RESULTS / f"logs/seg_seed{s}.csv" for s in SEEDS]); plt.show()
seg = pd.read_csv(RESULTS / "tables/segmentation.csv")
display(seg)
''')
code(r'''
# Canlı doğrulama: tohum-0 modeliyle N_QUICK test örneğinde tahmin, kayıtlı örnek bazlı Dice ile karşılaştırma
from src.segmentation.predict import load_model, predict_mask
from src.evaluation.metrics import dice
seg_model = load_model(ROOT / "checkpoints/segmentation/seed0/best.pt", DEVICE)
rows = read_index(PROCESSED, "test")[:N_QUICK]
ref = pd.read_csv(RESULTS / "seg_per_sample_test.csv", **DT).query("seed == 0").set_index("sample_id")
live = []
for r in rows:
    s = load_fixed_sample(PROCESSED, "test", r["sample_id"])
    pm, pc = predict_mask(seg_model, s["damaged"])
    live.append({"sample_id": r["sample_id"], "severity": r["severity"], "dice_live": dice(pm, s["mask"]),
                 "dice_kayıtlı": ref.at[r["sample_id"], "dice_binary"]})
live = pd.DataFrame(live)
print(f"Canlı Dice (n={len(live)}): {live.dice_live.mean():.4f} · kayıtlı: {live['dice_kayıtlı'].mean():.4f} · "
      f"en büyük fark {np.abs(live.dice_live - live['dice_kayıtlı']).max():.4f}")
assert np.abs(live.dice_live - live["dice_kayıtlı"]).max() < 0.02
''')

md(r"""
## 4. Restorasyon yöntemleri
| Yöntem | Fikir | Karmaşıklık |
|---|---|---|
| **Telea** (2004) | Hızlı ilerleme yöntemi: delik sınırdan içeri, komşuların ağırlıklı ortalamasıyla doldurulur | $O(N \log N)$, $N$ = delik pikseli |
| **Navier–Stokes** (Bertalmio 2001) | İzofotları akışkan denklemleriyle deliğe taşır | $O(N \cdot \text{iterasyon})$ |
| **PConv U-Net** (Liu 2018) | Kısmi evrişim: yalnız geçerli piksellerle evrişim, maske katman katman güncellenir | $O(H W \sum_\ell C_\ell^2 k^2)$ |
| Conv U-Net (ablasyon) | Aynı mimari, sıradan evrişim + maske giriş kanalı | aynı |

Ağ çıktısı yalnız delikte kullanılır: $\hat I = M \odot \hat Y + (1 - M) \odot X$.
PConv kaybı (Liu 2018): delik/geçerli L1 + algısal + stil (VGG16) + toplam varyasyon. 40 epoch (son 8'i encoder BN
dondurularak ince ayar), 3 tohum. Conv ablasyonu 1 tohum, 20 dk süre bütçesiyle 32 epoch.
""")
code(r'''
if TRAIN:
    from src.inpainting.train import train_inpainting
    for s in SEEDS:
        train_inpainting(cfg, "pconv", s)
    train_inpainting(cfg, "conv", 0)

fig, ax = plt.subplots(figsize=(6, 3.2))
for name, color in [("pconv", "#c05621"), ("conv", "#2f855a")]:
    for s in SEEDS:
        p = RESULTS / f"logs/{name}_seed{s}.csv"
        if p.exists():
            d = pd.read_csv(p)
            ax.plot(d.epoch, d.val_mae_hole, color=color, alpha=0.8, label=f"{name} tohum {s}")
ax.set_xlabel("epoch"); ax.set_ylabel("val MAE_hole ↓"); ax.set_ylim(17, 30); ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.show()
''')
code(r'''
display(Image(FIG / "qualitative.png", width=900))
''')

md(r"""
## 5. Özellik çıkarımı ve seçiciler
**14 özellik, 5 grup:** alan (alan oranı, bileşen sayısı, en büyük bileşen payı) · genişlik (iskelet üzerinde
$2\cdot DT - 1$; ortalama ve maksimum) · geometri (uzama, katılık, kompaktlık) · bağlam (maskeyi çevreleyen 7 px
halkada gradyan ortalaması ve gri varyans) · tür (segmentasyonun verdiği tür oranları). Maliyet $O(HW)$.

**Etiket:** her örnek için yöntemlerin LPIPS_hole değeri $q_m$ ve süresi $t_m$ ölçülür;
$\mathcal S = \{m : q_m \le (1+\varepsilon) \min_k q_k\}$, $y = \arg\min_{m \in \mathcal S} t_m$, $\varepsilon = 0.05$.
Süreler CPU'da ölçülür (GPU'da PConv klasiklerden hızlı olur ve ödünleşim kaybolur).

**Seçiciler:** kural tabanlı (3 eşik, val'de ızgara araması) ve Random Forest (300 ağaç, hiperparametreler
kaynak görüntüye göre `GroupKFold` ile). Eğitim val'de (tahmin maskeleri), değerlendirme testte; her sistem tohumu için ayrı.
""")
code(r'''
# Canlı doğrulama: N_QUICK örnekte özellikleri yeniden çıkar, kayıtlı CSV ile karşılaştır
from src.features.extract import extract_features, FEATURE_NAMES, FEATURE_GROUPS
fref = pd.read_csv(RESULTS / "features_test_pred.csv", **DT).query("seed == 0").set_index("sample_id")
diffs = []
for r in rows:
    s = load_fixed_sample(PROCESSED, "test", r["sample_id"], pred_seed=0)
    f = extract_features(s["damaged"], (s["pred_class"] > 0).astype(np.uint8), s["pred_class"])
    diffs.append(max(abs(f[k] - fref.at[r["sample_id"], k]) / (abs(fref.at[r["sample_id"], k]) + 1) for k in FEATURE_NAMES))
print(f"Özellikler: {len(FEATURE_NAMES)} · gruplar {list(FEATURE_GROUPS)} · en büyük göreli fark {max(diffs):.2e}")
assert max(diffs) < 1e-3
''')
code(r'''
from src.selector.labels import label_distribution
from src.selector import evaluate as ev
val_bench = pd.read_csv(RESULTS / "raw/val_pred.csv", **DT)
test_bench = pd.read_csv(RESULTS / "raw/test_pred.csv", **DT)
val_feat = pd.read_csv(RESULTS / "features_val_pred.csv", **DT)
test_feat = pd.read_csv(RESULTS / "features_test_pred.csv", **DT)
print("Etiket dağılımı (%), ε duyarlılığı (val):")
display(label_distribution(val_bench))

t0 = time.perf_counter()
res = ev.evaluate_systems(val_feat, val_bench, test_feat, test_bench, SEEDS, cfg["selector"], measure=False)
print(f"Seçiciler {len(SEEDS)} tohumda eğitildi ve değerlendirildi ({time.perf_counter() - t0:.0f} s)")
for s, rf in res["rf"].items():
    print(f"  tohum {s}: RF {rf.params_}, GroupKFold doğruluğu {rf.cv_acc_:.3f} · kural eşikleri "
          + "width_max ≤ {width_max:.3g}, area_ratio ≤ {area_ratio:.3g} → NS if elongation ≥ {elongation:.3g}"
          .format(**res["rule"][s].params_))
''')

md(r"""
## 6. Deneysel sonuçlar
### 6.1 Sistem karşılaştırması (test, tahmin maskesi, 3 tohum, ortalama ± std)
Seçim süresi (özellik çıkarımı + sınıflandırıcı, tek örnek, tek çekirdek) önceden ölçülen değerlerdir
(`scripts/evaluate_selectors.py`); kalite sütunları yukarıdaki canlı hesapla aynı olmalıdır.
""")
code(r'''
saved = pd.read_csv(RESULTS / "tables/selectors.csv", index_col=0)
live_sum = ev.summarize(res["per_seed"])
assert np.allclose(saved.loc[live_sum.index, "lpips_hole_mean"], live_sum["lpips_hole_mean"], atol=1e-6)
cols = {"lpips_hole": "LPIPS_hole ↓", "mae_hole": "MAE_hole ↓", "ssim": "SSIM ↑", "total_ms": "Süre ms (seçim dahil)",
        "correct": "Etiket doğruluğu"}
tab = pd.DataFrame({name: [f"{m:.4f} ± {s:.4f}" if c != "total_ms" else f"{m:.1f} ± {s:.1f}"
                           for m, s in zip(saved[f"{c}_mean"], saved[f"{c}_std"])] for c, name in cols.items()},
                   index=saved.index)
tab["Telea/NS/PConv seçimi (%)"] = [" / ".join(f"{saved.at[i, f'share_{m}_mean'] * 100:.0f}" for m in ["telea", "ns", "pconv"])
                                   for i in saved.index]
display(tab)
display(pd.read_csv(RESULTS / "tables/selector_wilcoxon.csv").round(5))
display(Image(FIG / "selector_tradeoff.png", width=560))
''')
md(r"""
**Yorum.** RF seçici, her zaman PConv kullanmaya göre daha iyi algısal kalite (LPIPS_hole −%5, her tohumda Wilcoxon
p < 1e-3) ve %36 daha kısa inpainting süresi veriyor: örneklerin yaklaşık yarısında klasik yöntemler PConv kadar
iyi ya da daha iyi, yani yöntemler birbirini tamamlıyor. Ancak 300 ağaçlı RF'nin tek örnek tahmin maliyeti (~9 ms) ile
özellik çıkarımı (~2.4 ms) eklenince toplam süre PConv'dan biraz uzun. Oracle (0.2235 LPIPS, 14.7 ms) seçici için
kalan payı gösteriyor.
""")
md(r"""
### 6.2 Yöntem × şiddet (test, GT maske) ve hipotez testi (H1)
""")
code(r'''
from src.evaluation import analysis as an
gt_bench = pd.read_csv(RESULTS / "raw/test_gt.csv", **DT)
long = an.method_by_severity(gt_bench)
print("LPIPS_hole (ortalama ± std, tohumlar)"); display(an.pretty(long, "lpips_hole"))
print("MAE_hole"); display(an.pretty(long, "mae_hole", 2))
w = an.wilcoxon_table(gt_bench)
display(w[w.severity != "all"].round(4))
display(Image(FIG / "quality_time.png", width=560))
''')
md(r"""
**H1:** Hasar şiddeti arttıkça bütün yöntemlerin kalitesi düşüyor; PConv algısal metrikte (LPIPS) her şiddette
klasik yöntemlerden iyi, ancak MAE'de her şiddette kötü (klasikler bulanık ama piksel ortalamasına yakın doldurur).
Düşük şiddette fark küçülüyor (NS–PConv p = 0.04): bu, küçük hasarda hızlı yöntemin yeterli olduğu varsayımını destekliyor.
""")

md(r"""
## 7. Ablasyonlar
""")
code(r'''
print("Özellik grupları (birikimli; RF, test):"); display(pd.read_csv(RESULTS / "tables/ablation_features.csv").round(4))
B = {s: pd.read_csv(RESULTS / f"raw/test_{s}.csv", **DT) for s in ["gt", "pred", "pred_dilated"]}
ma = an.mask_ablation(B)
print("Maske kaynağı (gt / pred / pred_dilated):")
display(ma.pivot(index="method", columns="mask_source", values="lpips_hole_mean").round(4))
print("Kısmi evrişim: PConv vs Conv (aynı tohum, GT maske):")
display(an.pconv_vs_conv(B["gt"]).round(4))
''')
md(r"""
- **Özellikler:** bağlam özellikleri (halka gradyanı/varyansı) doğruluğu 0.48 → 0.56 çıkarıyor; tür oranları ek katkı yapmıyor.
- **Maske:** tahmin maskesiyle kayıp küçük (segmentasyon Dice 0.994); 3 px genişletme ise bütün yöntemleri kötüleştiriyor.
- **Kısmi evrişim:** tek tohumda Conv, LPIPS'te PConv'dan iyi, MAE'de kötü; kesin üstünlük iddia edilmiyor.
""")

md(r"""
## 8. Başarısızlık analizi
Adaptif sistemin (RF, tohum 0) en kötü 8 test örneği. Neden sınıflandırması: maske (Dice < 0.9) · seçici (yanlış
yöntem ve kalite kaybı > 0.02) · hasar büyük (en iyi yöntem de kötü).
""")
code(r'''
display(pd.read_csv(RESULTS / "tables/failures.csv"))
display(Image(FIG / "failures.png", width=800))
''')
md(r"""
En kötü örneklerin çoğunda hata **seçicide**: büyük, tek parça lekelerde (alan %20–30) Telea seçilmiş, PConv
gerekirdi. Maske hatası yok. İyileştirme: alan ve bağlam özelliklerine göre maliyet duyarlı eğitim (yanlış klasik
seçimin cezası büyük).
""")

md(r"""
## 9. Tekrarlanabilirlik: benchmark'ın canlı yeniden hesaplanması
N_QUICK test örneğinde, tohum-0 tahmin maskesiyle Telea, NS ve PConv yeniden çalıştırılır ve metrikler kayıtlı
satırlarla karşılaştırılır (süreler donanıma bağlı olduğu için karşılaştırılmaz).
""")
code(r'''
from src.evaluation.benchmark import run_benchmark
tmp = ROOT / "results/raw/_notebook_check.csv"
tmp.unlink(missing_ok=True)
run_benchmark(cfg, "test", "pred", methods=["telea", "ns", "pconv"], seeds=[0], limit=N_QUICK, out_path=tmp,
              device="cpu")
chk = pd.read_csv(tmp, **DT).merge(test_bench, on=["sample_id", "method", "seed"], suffixes=("", "_kayıtlı"))
tmp.unlink()
for m in ["mae_hole", "lpips_hole", "psnr"]:
    print(f"{m}: en büyük mutlak fark {np.abs(chk[m] - chk[m + '_kayıtlı']).max():.2e}")
assert np.abs(chk.mae_hole - chk.mae_hole_kayıtlı).max() < 0.05
''')

md(r"""
## 10. Birim testleri
Hasar sentezi değişmezleri, veri ayrımı, segmentasyon metrikleri, inpainting arayüzü, özellikler ve seçiciler.
""")
code(r'''
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:warnings", "-p", "no:cacheprovider"],
                   cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout[-600:])
assert r.returncode == 0
''')

md(r"""
## 11. Mini demo: tek görüntüde uçtan uca restorasyon
Hasarlı görüntü → U-Net maskesi → 14 özellik → RF seçimi → seçilen yöntem → birleştirme.
""")
code(r'''
from src.inpainting import get_inpainter
INP = {"telea": get_inpainter("telea"), "ns": get_inpainter("ns"),
       "pconv": get_inpainter("pconv", checkpoint=ROOT / "checkpoints/inpainting/pconv/seed0/best.pt", device="cpu")}
rf0 = res["rf"][0]

def restore(image: np.ndarray) -> tuple[np.ndarray, dict]:
    t = time.perf_counter()
    mask, cls = predict_mask(seg_model, image)
    feats = extract_features(image, mask, cls)
    method = rf0.predict(pd.DataFrame([feats]))[0]
    out = INP[method](image, mask)
    return out, {"yöntem": method, "alan": f"%{100 * feats['area_ratio']:.1f}", "maske": mask, "sınıf": cls,
                 "süre_ms": (time.perf_counter() - t) * 1000}

picks = [r["sample_id"] for r in rows if r["severity"] in ("low", "high")][:2] + [rows[5]["sample_id"]]
fig, axes = plt.subplots(len(picks), 4, figsize=(11, 2.9 * len(picks)))
for ax, sid in zip(axes, picks):
    s = load_fixed_sample(PROCESSED, "test", sid)
    out, info = restore(s["damaged"])
    for a, im, ti in zip(ax, [s["damaged"], colorize_mask(info["sınıf"]), out, s["clean"]],
                         ["hasarlı", f"maske ({info['alan']})", f"çıktı: {info['yöntem']} · {info['süre_ms']:.0f} ms", "GT"]):
        a.imshow(im); a.set_title(ti, fontsize=9); a.axis("off")
plt.tight_layout(); plt.show()
''')
md(r"""
## Sonuç
Hasar türü ve şiddetini kullanan adaptif seçim, tek bir yöntemi her yerde kullanmaktan daha iyi algısal kalite ve
daha düşük inpainting süresi sağladı; seçim maliyeti ve seçici doğruluğu (0.56, Oracle'a göre kalan pay) ana
sınırlılıklar. Ayrıntılar raporda.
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
