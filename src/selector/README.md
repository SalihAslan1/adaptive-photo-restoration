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

## Yapılacaklar
- [ ] `make_labels` + etiket dağılımı (sınıf dengesizliği var mı?)
- [ ] ε duyarlılık analizi (0.02, 0.05, 0.10)
- [ ] Kural tabanlı seçici + grid search
- [ ] RF + GroupKFold + özellik önemleri
- [ ] Baseline'lar ve Oracle
- [ ] Test karşılaştırma tablosu (3 tohum, ortalama ± std)
- [ ] Özellik ablasyonu
- [ ] Karışıklık matrisi: seçici en çok hangi yöntemleri karıştırıyor?
- [ ] Testler: tek sınıflı veriyle `fit` hata vermiyor; `predict` geçerli yöntem adı döndürüyor
- [ ] Rapor: Yöntem → seçici alt bölümü, algoritma kutusu ve Big-O (RF tahmini $O(T\cdot d)$)
