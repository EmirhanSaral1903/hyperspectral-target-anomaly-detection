# Hiperspektral Hedef ve Anomali Tespiti (AVIRIS Cuprite / EnMAP / CRISM)

[![tests](https://github.com/EmirhanSaral1903/hyperspectral-target-anomaly-detection/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/EmirhanSaral1903/hyperspectral-target-anomaly-detection/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Uzay ve hava tabanlı hiperspektral görüntüleme sistemlerinde (**AVIRIS**, **EnMAP**, **MRO/CRISM**) boyut indirgeme, uç bileşen (endmember) çıkarma, doğrusal spektral ayrıştırma (unmixing), hedef tespiti, anomali tespiti ve **USGS Spektral Kütüphanesi** ile mineralojik doğrulama süreçlerini tek bir modüler Python paketinde birleştiren uçtan uca analiz projesi.

---

## 1. Radar Tespit Teorisi ile Hiperspektral Tespit Arasındaki Matematiksel Bağ

Hiperspektral hedef ve anomali tespiti, istatistiksel sinyal işleme açısından **dizi radar (array radar) ve STAP (Space-Time Adaptive Processing) tespit teorisinin doğrudan spektral karşılığıdır**.

- Radar sistemlerinde $N$ anten elemanı veya uzay-zaman darbesi boyunca tanımlanan karmaşık gözlem vektörü $\mathbf{x} \in \mathbb{C}^N$, hiperspektral görüntülemede $B$ spektral bant boyunca tanımlanan reel yansıtım vektörüne $\mathbf{x} \in \mathbb{R}^B$ dönüşür.
- Radar yankısındaki istenmeyen yüzey/hava paraziti (*clutter*), hiperspektral sahnede bilinmeyen arka plan jeolojisine ($\boldsymbol{\mu}, \boldsymbol{\Sigma}$) karşılık gelir.
- Radar yönlendirme vektörü (*steering vector*) $\mathbf{s}$, hiperspektral hedefin laboratuvar spektral imzası $\mathbf{d}$ ile birebir aynı matematiksel rolü oynar.

| Hiperspektral Algoritma | Radar Tespit Teorisi Karşılığı | Hipotez / Optimizasyon Modeli | Temel Özellik |
|---|---|---|---|
| **SMF** (Spectral Matched Filter) | **AMF** (Adaptive Matched Filter) / Toplamsal GLRT | $H_0: \mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$<br>$H_1: \mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu} + a\tilde{\mathbf{d}}, \boldsymbol{\Sigma})$ | Beyazlatılmış uzayda maksimum SNR; arka plan varyans ölçeklemesine duyarlı |
| **ACE** (Adaptive Coherence Estimator) | **ASD** (Adaptive Subspace Detector / Kraut–Scharf) | $H_0: \mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \sigma_0^2\boldsymbol{\Sigma})$<br>$H_1: \mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu} + a\tilde{\mathbf{d}}, \sigma_1^2\boldsymbol{\Sigma})$ | **CFAR (Constant False Alarm Rate):** Topografik aydınlanma ve ölçek değişimine karşı değişmez |
| **CEM** (Constrained Energy Minimization) | **MVDR / Capon Hüzme Şekillendirici** | $\min_{\mathbf{w}} \mathbf{w}^T \mathbf{R} \mathbf{w} \quad \text{s.t.} \quad \mathbf{w}^T \mathbf{d} = 1$ | Hedef yönünde birim kazanç korurken toplam parazit enerjisini minimize eden FIR süzgeç |
| **Global RX** (Reed–Xiaoli) | **Mahalanobis NHD** (Non-Homogeneity Detector) | $D_{\text{RX}}(\mathbf{x}) = (\mathbf{x}-\boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} (\mathbf{x}-\boldsymbol{\mu})$ | $H_0$ altında $D_{\text{RX}} \sim \chi^2_B$; analitik CFAR eşiği (`rx_cfar_threshold`) |
| **Local RX** (Çift Pencereli) | **CA-CFAR** (Cell-Averaging CFAR + Guard Cells) | Test hücresi (CUT) çevresinde koruma penceresi + dış arka plan halkası | Durağan olmayan yerel arka planlarda uyarlamalı tespit; koruma hücreleri hedef öz-sönümlemesini önler |
| **Kovaryans Düzenlileştirme** | **STAP Diagonal Loading** | $\boldsymbol{\Sigma}_{\text{reg}} = (1-\alpha)\boldsymbol{\Sigma} + \alpha \frac{\operatorname{tr}(\boldsymbol{\Sigma})}{B}\mathbf{I}$ | Küçük örneklemde kötü koşullu kovaryans tersini kararlılaştırır |

### Matematiksel Formülasyonlar

Merkezlenmiş piksel vektörü $\tilde{\mathbf{x}} = \mathbf{x} - \boldsymbol{\mu}$, merkezlenmiş hedef spektrumu $\tilde{\mathbf{d}} = \mathbf{d} - \boldsymbol{\mu}$, arka plan kovaryansı $\boldsymbol{\Sigma}$ ve örneklem korelasyon matrisi $\mathbf{R} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i \mathbf{x}_i^T$ olmak üzere:

1. **Spectral Matched Filter (SMF / Radar AMF):**
   $$D_{\text{SMF}}(\mathbf{x}) = \frac{\tilde{\mathbf{d}}^T \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}}}{\sqrt{\tilde{\mathbf{d}}^T \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{d}}}}$$

2. **Adaptive Coherence Estimator (ACE / Radar ASD):**
   $$D_{\text{ACE}}(\mathbf{x}) = \frac{(\tilde{\mathbf{d}}^T \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}})^2}{(\tilde{\mathbf{d}}^T \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{d}})(\tilde{\mathbf{x}}^T \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}})}$$
   Ters fazlı (negatif korelasyonlu) yanlış alarmları elemek için `ace_detector(..., signed=True)` işaretli kök biçimi $\operatorname{sign}(\tilde{\mathbf{d}}^T \boldsymbol{\Sigma}^{-1} \tilde{\mathbf{x}})\sqrt{D_{\text{ACE}}(\mathbf{x})} \in [-1, 1]$ kullanır.

3. **Constrained Energy Minimization (CEM / Radar MVDR-Capon):**
   $$\mathbf{w}^* = \frac{\mathbf{R}^{-1}\mathbf{d}}{\mathbf{d}^T \mathbf{R}^{-1} \mathbf{d}}, \qquad D_{\text{CEM}}(\mathbf{x}) = (\mathbf{w}^*)^T \mathbf{x}$$

4. **Reed–Xiaoli (RX) ve Reed–Mallett–Brennan (RMB) Kuralı:**
   $$D_{\text{RX}}(\mathbf{x}) = (\mathbf{x}-\boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})$$
   Radar STAP teorisindeki **RMB kuralı** gereği örneklem kovaryans matrisinin 3 dB kayıp sınırında kararlı kestirimi için $N_{\text{bg}} \ge 2B$ arka plan örneği gerekir. 188 bantlı bir küpte $15 \times 15$ dış ve $5 \times 5$ koruma penceresi $N_{\text{bg}} = 200 < 376$ piksel verir. Bu nedenle `local_rx()` yerel ters alma öncesinde PCA boyut sıkıştırma ($B_{\text{eff}} = 10 \Rightarrow N_{\text{bg}} = 200 \gg 20$) ve diagonal loading uygular.

---

## 2. Boyut İndirgeme ve Doğrusal Spektral Ayrıştırma (Unmixing)

- **PCA (`PCATransform`):** Bileşenleri toplam varyansa göre sıralar.
- **MNF (`MNFTransform`, Green et al., 1988):** Komşu pikseller arasındaki izotropik uzamsal kaydırma farklarından gürültü kovaryansı $\boldsymbol{\Sigma}_N$'yi tahmin eder, veriyi $\mathbf{W} = \mathbf{E}_N \boldsymbol{\Lambda}_N^{-1/2}$ ile gürültü-beyazlatır ve beyazlatılmış uzayda PCA uygular. Özdeğerler $\lambda_k = 1 + \text{SNR}_k$ ilişkisini sağlar; ilk $K$ bileşenden ters MNF dönüşümü gürültü giderir.
- **VCA (`vca`, Nascimento & Bioucas-Dias, 2005):** Otomatik SNR kestirimine göre projektif/afin alt uzay seçerek simpleks köşelerini çıkarır.
- **N-FINDR (`nfindr`, Winter, 1999):** $P-1$ boyutlu alt uzayda simpleks hacmini $V(\mathbf{E}) = |\det([\mathbf{1}; \mathbf{e}_1, \dots, \mathbf{e}_P])| / (P-1)!$ maksimize eden $P$ pikseli vektörleştirilmiş ters matris satır güncellemesiyle bulur.
- **UCLS / NCLS / FCLS (`abundance.py`):** Doğrusal Karışım Modeli $\mathbf{x} = \mathbf{M}^T \mathbf{a} + \mathbf{e}$ altında FCLS ($a_k \ge 0$, $\sum_k a_k = 1$) problemini Duchi et al. (2008) olasılık simpleksi izdüşümlü vektörleştirilmiş FISTA ile çözer.

---

## 3. Cuprite / EnMAP ve Mars CRISM Mineralojisi Bağlantısı

Nevada'daki **Cuprite** hidrotermal alterasyon sahası, Mars'taki sulu alterasyon ortamlarının temel Dünya kalibrasyon analoglarından biridir. AVIRIS (370–2508 nm), EnMAP (420–2450 nm) ve MRO/CRISM (362–3920 nm) aynı SWIR titreşimsel soğurma fiziğini (1.0–2.5 µm) kullanır:

| Mineral | Kimyasal Formül | Tanısal Bant Merkezleri (nm) | Mars CRISM Bağlantısı |
|---|---|---|---|
| **Alunite** | $\text{KAl}_3(\text{SO}_4)_2(\text{OH})_6$ | 1478, **1762**, **2165**, 2322 | Asit-sülfat alterasyonu (Cross Crater, Terra Sirenum); `BD1750`, `BD2165` |
| **Kaolinite** | $\text{Al}_2\text{Si}_2\text{O}_5(\text{OH})_4$ | **1395/1414**, **2163/2206** dubleti | Al-fillosilikat aşınma (Mawrth Vallis, Jezero); `BD2165`, `BD2210` |
| **Calcite** | $\text{CaCO}_3$ | 1875, 1995, **2335**, 2485 | Karbonat yatakları (Jezero kenar karbonatları, Nili Fossae); `BDCARB` |
| **Jarosite** | $\text{KFe}_3(\text{SO}_4)_2(\text{OH})_6$ | **433**, **915**, 1852, **2265** | Asidik $\text{Fe}^{3+}$ sülfat (Meridiani Planum, Mawrth Vallis); `BD2265` |
| **Chalcedony** | $\text{SiO}_2 \cdot n\text{H}_2\text{O}$ | 1415, 1910, **2225** | Hidratlı silika (Gusev Home Plate, Noctis Labyrinthus); `BD2210_2` |
| **Buddingtonite** | $(\text{NH}_4)\text{AlSi}_3\text{O}_8$ | 1560, **2020**, **2118** | Klasik Cuprite nadir hedef minerali; amonyumlu faz astrobiyoloji analoğu |

### USGS Doğrulama Metrikleri
Çıkarılan her endmember, USGS referans kütüphanesiyle dört metrik üzerinden eşleştirilir (`validation/spectral_matching.py`):
1. **SAM (derece)** — Aydınlanma değişmez spektral açı
2. **Pearson $r$** — Tam VNIR–SWIR doğrusal korelasyonu
3. **SID** — Simetrik Kullback–Leibler spektral bilgi ıraksaması
4. **SWIR Süreklilik Giderilmiş Korelasyon ($r_{\text{CR}}$, 1950–2480 nm)** — Üst dışbükey zarf (`continuum_removal`) sonrası soğurma bant şekli korelasyonu (USGS *Tetracorder* & CRISM standardı)

---

## 4. Sentetik Cuprite Benchmark Sonuçları (Doğrulanmış Çıktılar)

`python scripts/run_pipeline.py --mode synthetic --output-dir docs/figures` çalıştırması (120×120×188, SNR=35 dB, $\pm\%8$ topografik gölgelenme, 5 arka plan minerali, 8 uç bileşen):

- **Hedef:** `Buddingtonite`, bolluk %90'dan %3'e kadar alt-piksel (8 bölge, 152 piksel).
- **Spektral değişkenlik ("inverse crime" yok):** Her hedef pikseline kütüphane spektrumunun kendine özgü bozulmuş bir kopyası yerleştirilir: bant merkezi kayması ($\sigma = 4$ nm) ve düzgün çarpımsal kazanç bozulması ($\sigma = \%3$). Dedektörlere ise bozulmamış kütüphane spektrumu verilir.
- **Anomali:** `Jarosite` (4 nokta) ve yapay dar bantlı bir aykırı değer (2×2 piksel, kütüphanede karşılığı yok).
- **Tam yer gerçeği:** `SyntheticScene.all_abundances`, arka plan, hedef ve anomali minerallerini içerir. Arka plan bollukları, hedef veya anomali eklenen piksellerde $(1-\alpha)$ ile ölçeklenir, böylece her pikselde toplam 1 olur. Aykırı değer pikselleri bolluk değerlendirmesinin dışında tutulur.

| Aşama / Algoritma | Doğrulanmış Metrik |
|---|---|
| **PCA (İlk 12 Bileşen)** | Kümülatif açıklanan varyans: **%96.38** |
| **MNF (İlk 5 Bileşen)** | Tahmini SNR: **[142.19, 93.20, 50.30, 45.17, 21.69]** |
| **VCA → USGS Doğrulama** | 7 mineralin tamamı SAM ≤ **1.06°** ile bulundu; aykırı değer bileşeni `Unmatched` olarak işaretlendi (SAM 15.9°). Ortalama SAM (aykırı değer dahil): **2.44°** |
| **N-FINDR → USGS Doğrulama** | Ortalama SAM: **3.19°** |
| **FCLS (VCA uç bileşenleri)** | Geri çatım RMSE: **0.00983** \| Yer gerçeği bolluk RMSE: **0.0858** |

| Hedef Dedektörü | AUC | $P_D @ P_{FA}=\%1$ | $P_D @ P_{FA}=\%0.5$ |
|---|---|---|---|
| **SMF (AMF)** | 0.9863 | 0.888 | 0.875 |
| **ACE (ASD/CFAR)** | 0.9862 | 0.888 | 0.875 |
| **CEM (MVDR)** | **0.9889** | **0.908** | 0.875 |
| **SAM (Kosinüs)** | 0.9181 | 0.750 | 0.743 |

Arka plan istatistiği kullanan dedektörler (SMF/ACE/CEM), arka plan modeli olmayan SAM'i alt-piksel hedeflerde açık farkla geçer. Kaçırılan hedefler %3–%5 bolluklu bölgelerdir.

| Anomali Dedektörü | AUC | $P_D @ P_{FA}=\%0.5$ |
|---|---|---|
| **Global RX** | 1.0000 | 1.000 |
| **Local RX (CA-CFAR)** | 1.0000 | 1.000 |

**Teorik CFAR eşikleri:** Global RX için $\chi^2_{188}$, $P_{FA}=\%5$: **220.99** \| $\%1$: **236.03** \| $\%0.5$: **241.69**. Local RX için PCA sonrası $\chi^2_{10}$: **18.31** \| **23.21** \| **25.19**.

$P_D @ P_{FA}$, ROC üzerinde $P_{FA} \le$ hedef koşulunu sağlayan en yüksek $P_D$ olarak (Neyman–Pearson çalışma noktası) hesaplanır.

Üretilen tüm grafikler `docs/figures/` dizininde yer alır (`01_scene_overview.png` – `09_anomaly_roc_curves.png`).

---

## 5. Kurulum ve Kullanım

```bash
# 1. Bağımlılıkları kurun
pip install -r requirements.txt
# EnMAP GeoTIFF desteği için (opsiyonel):
pip install rasterio

# 2. Referans kütüphaneyi ve gerçek veri rehberini oluşturun
python scripts/download_data.py

# 3. Birim testlerini çalıştırın (13/13)
python -m unittest discover -s tests -v

# 4. Sentetik Cuprite benchmark hattını çalıştırın
python scripts/run_pipeline.py --mode synthetic --output-dir outputs

# 5. Gerçek AVIRIS Cuprite (.mat veya ENVI .hdr)
python scripts/run_pipeline.py --mode aviris --input data/raw/cuprite/CupriteS1_R188.mat --target-mineral Buddingtonite

# 6. Gerçek EnMAP L2A GeoTIFF (+ METADATA.XML)
python scripts/run_pipeline.py --mode enmap --input data/raw/enmap/<URUN>-SPECTRAL_IMAGE.TIF --target-mineral Alunite --skip-local-rx
```

---

## 6. Proje Dizin Yapısı

```text
hyperspectral-target-anomaly-detection/
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── default_config.json
├── data/
│   ├── README_DATA.md
│   └── usgs_library/
│       └── cuprite_reference_spectra.json
├── docs/
│   └── figures/                      # Pipeline tarafından üretilmiş 9 grafik + metrics_report.json
├── scripts/
│   ├── download_data.py
│   └── run_pipeline.py
├── src/hsi_detection/
│   ├── io/                           # ENVI (AVIRIS/CRISM), .mat, EnMAP GeoTIFF+XML, USGS SPLIB07, sentetik üreteç
│   ├── preprocessing/                # PCA, MNF, Convex-Hull Continuum Removal, Band Depth
│   ├── unmixing/                     # VCA, N-FINDR, UCLS, NCLS, FCLS (simplex-projected FISTA)
│   ├── detection/                    # SMF, ACE, CEM, SAM, Global RX, Local RX (CA-CFAR), CFAR eşiği
│   ├── validation/                   # USGS eşleştirme (SAM, Pearson r, SID, SWIR CR), ROC/AUC/P_D@P_FA
│   └── visualization/                # Tüm görselleştirme ve ROC grafikleri
└── tests/                            # 13 birim testi
```

---

## 7. Referanslar

- Clark, R. N., et al. (2003). *Imaging spectroscopy: Earth and planetary remote sensing with the USGS Tetracorder and expert systems.* JGR: Planets, 108(E12).
- Green, A. A., Berman, M., Switzer, P., & Craig, M. D. (1988). *A transformation for ordering multispectral data in terms of image quality with implications for noise removal.* IEEE TGRS, 26(1), 65–74.
- Kraut, S., Scharf, L. L., & McWhorter, L. T. (2001). *Adaptive subspace detectors.* IEEE TSP, 49(1), 1–16.
- Manolakis, D., & Shaw, G. (2002). *Detection algorithms for hyperspectral imaging applications.* IEEE Signal Processing Magazine, 19(1), 29–43.
- Nascimento, J. M. P., & Bioucas-Dias, J. M. (2005). *Vertex Component Analysis: A fast algorithm to unmix hyperspectral data.* IEEE TGRS, 43(4), 898–910.
- Reed, I. S., & Yu, X. (1990). *Adaptive multiple-band CFAR detection of an optical pattern with unknown spectral distribution.* IEEE ASSP, 38(10), 1760–1770.
- Viviano-Beck, C. E., et al. (2014). *Revised CRISM spectral parameters and summary products based on the currently detected mineral diversity on Mars.* JGR: Planets, 119(6), 1403–1431.
- Winter, M. E. (1999). *N-FINDR: An algorithm for fast autonomous spectral end-member determination in hyperspectral data.* Proc. SPIE 3753, 266–275.

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
