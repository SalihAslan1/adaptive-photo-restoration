# src/selector/ — Adaptif yöntem seçiciler (projenin özgün katkısı)

**Sorumlu:** Kişi A · **Bitiş:** Cumartesi akşam
**Bağımlılık:** B'nin val kümesindeki benchmark CSV'si (`results/raw/val_*.csv`)

## Amaç
Hasar özelliklerinden, o örnek için kullanılacak restorasyon yöntemini
(`telea` | `ns` | `pconv`) seçmek.

## Etiket tanımı (önemli)
Her val örneği için üç yöntemin hasarlı bölgedeki LPIPS değeri $q_m$ ve süresi $t_m$ bilinir:
$$
\mathcal{S} = \{\, m : q_m \le (1+\varepsilon)\, \min_k q_k \,\}, \qquad
y = \arg\min_{m \in \mathcal{S}} t_m
$$
Yani etiket, **yeterli kalitedeki en hızlı yöntemdir** (ε = 0.05, `configs/default.yaml`).
Etiket yalnızca kaliteye göre konsaydı PConv hep kazanırdı ve seçici anlamsızlaşırdı.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `labels.py` | Benchmark CSV'sinden etiket üretimi (`make_labels(df, eps)`) |
| `rule_based.py` | Eşik tabanlı seçici + val'de grid search |
| `rf.py` | Random Forest seçici, GroupKFold ile hiperparametre seçimi |
| `baselines.py` | Sabit yöntem seçicileri, rastgele seçici, Oracle |

## Kural tabanlı seçici
```
if width_max <= w_t and area_ratio <= a_t:
    return "ns" if elongation >= e_t else "telea"    # ince ve uzun hasarda NS
else:
    return "pconv"
```
$w_t, a_t, e_t$ değerleri val kümesinde grid search ile, **ortalama fayda** en yüksek olacak şekilde seçilir.
Fayda = kalite cezası + λ·süre. Alternatif olarak etiket doğruluğu (accuracy) da kullanılabilir; hangisi seçildiyse rapora yazılır.

## Random Forest
- `RandomForestClassifier(n_estimators=300, class_weight="balanced")`
- Hiperparametreler (`max_depth`, `min_samples_leaf`) için `GroupKFold(groups=source_id)`.
  **Aynı kaynak fotoğrafın varyantları hem train hem validation katlamasına düşmemeli.**
- Eğitim val kümesinde yapılır; train kümesi kullanılmaz (PConv onu ezberledi).
- Her tohum için ayrı RF (`random_state = seed`)
- Çıktı: özellik önemleri grafiği (rapor için güzel bir şekil)

## Karşılaştırma (test kümesi, tahmin maskesiyle)
| Sistem | Ortalama LPIPS_hole | MAE_hole | PSNR | SSIM | Ort. süre (ms) | Etiket doğruluğu |
|---|---|---|---|---|---|---|
| Hep Telea / Hep NS / Hep PConv | | | | | | |
| Rastgele | | | | | | |
| **Kural tabanlı** | | | | | | |
| **RF** | | | | | | |
| Oracle | | | | | | |

Seçici bir yöntem seçtikten sonra o yöntemin çıktısı benchmark'tan okunur. Yeniden inpainting
çalıştırmaya gerek yoktur, sadece seçim süresi eklenir.

## Ablasyon (A)
RF'yi özellik alt kümeleriyle eğitin: `area` → `area+width` → `area+width+geometry` → tümü.
Sonuç tablosu ve grafiği `results/tables/ablation_features.csv` dosyasına yazılır.

## Çalıştırma
```
powershell -ExecutionPolicy Bypass -File scripts/run_all_benchmarks.ps1   # ~24 dk, ağlar CPU'da (süre ölçümü)
python scripts/evaluate_selectors.py                                     # ~2 dk → results/tables/selector*.csv
```
Kural eşikleri val'de **etiket doğruluğuna** göre seçildi. Seçim süresi = özellik çıkarımı (~2,4 ms) + sınıflandırıcı
(RF 300 ağaç, tek örnek, tek çekirdek ~8,9 ms). Segmentasyon süresi bütün sistemlerde ortak olduğu için eklenmedi.

## Sonuçlar (test, `pred` maskesi, 3 tohum, ortalama ± std)
| Sistem | LPIPS_hole ↓ | MAE_hole ↓ | Süre (ms, seçim dahil) | Etiket doğruluğu | Seçim T/NS/PC (%) |
|---|---|---|---|---|---|
| Hep Telea | 0.2767 ± 0.0004 | 16.05 | 6.0 | 0.234 | 100/0/0 |
| Hep NS | 0.2736 ± 0.0005 | 15.79 | 6.3 | 0.272 | 0/100/0 |
| Hep PConv | 0.2584 ± 0.0105 | 18.48 | 24.0 | 0.494 | 0/0/100 |
| Rastgele | 0.2718 ± 0.0045 | 16.80 | 12.1 | 0.322 | 32/34/34 |
| Kural tabanlı | 0.2548 ± 0.0097 | 17.92 | 23.2 | 0.553 | 0/15/85 |
| **RF** | **0.2455 ± 0.0067** | 16.95 | 26.6 (inpainting 15.4 + seçim 11.2) | 0.563 | 20/26/54 |
| Oracle | 0.2235 ± 0.0060 | 16.73 | 14.7 | 1.000 | 23/27/49 |

- RF, "Hep PConv"tan hem daha iyi kalite (LPIPS_hole −%5) hem %36 daha kısa inpainting süresi veriyor; Wilcoxon (eşli,
  her tohumda ayrı) p < 1e-3 (LPIPS) ve p < 1e-60 (süre) → `results/tables/selector_wilcoxon.csv`. Ancak seçim maliyeti
  (11 ms) dahil edildiğinde toplam süre PConv'dan biraz uzun: maliyetin çoğu 300 ağaçlı RF'nin tek örnek tahmini.
- Kalitenin "Hep PConv"tan iyi çıkması: örneklerin ~%50'sinde klasik yöntemler PConv'dan (ε içinde) iyi ya da eşit;
  yöntemler tamamlayıcı. Oracle bunun üst sınırını gösteriyor (0.2235, 14.7 ms).
- Etiket doğruluğu orta (0.56): Telea ve NS çoğu örnekte neredeyse eşit kalitede (karışıklık matrisinde en çok
  karışan çift), bu hatalar kaliteyi pek etkilemiyor.
- Ablasyon: bağlam özellikleri (halka gradyanı/varyansı) doğruluğu 0.48 → 0.56 çıkarıyor; tür oranları ek katkı yapmıyor.
- ε duyarlılığı (val): ε = 0 → PConv %53, 0.05 → %47, 0.10 → %42.

## Yapılacaklar
- [x] `make_labels` + etiket dağılımı (sınıf dengesizliği var mı?)
- [x] ε duyarlılık analizi (0.02, 0.05, 0.10)
- [x] Kural tabanlı seçici + grid search
- [x] RF + GroupKFold + özellik önemleri
- [x] Baseline'lar ve Oracle
- [x] Test karşılaştırma tablosu (3 tohum, ortalama ± std)
- [x] Özellik ablasyonu
- [x] Karışıklık matrisi: seçici en çok hangi yöntemleri karıştırıyor?
- [x] Testler: tek sınıflı veriyle `fit` hata vermiyor; `predict` geçerli yöntem adı döndürüyor
- [ ] Rapor: Yöntem → seçici alt bölümü, algoritma kutusu ve Big-O (RF tahmini $O(T\cdot d)$)
