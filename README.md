# BIST 30 Çok Amaçlı Finansal Portföy Optimizasyonu (NSGA-II vs. MOPSO)

Borsa İstanbul'un en likit 20 BIST 30 hisse senedi üzerinde **Markowitz Modern Portföy Teorisi** çerçevesinde beklenen getiriyi maksimize ederken portföy riskini (varyansı/oynaklığı) minimize eden ve iki önde gelen çok amaçlı metasezgisel algoritmayı (**NSGA-II** ve **MOPSO**) bilimsel metriklerle kıyaslayan uçtan uca Python projesidir.

---

## İçindekiler

1. [Proje Amacı ve Matematiksel Formülasyon](#proje-amacı-ve-matematiksel-formülasyon)
2. [Proje Klasör Yapısı](#proje-klasör-yapısı)
3. [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
4. [Veri Seti (BIST 30)](#veri-seti-bist-30)
5. [Deneysel Kurulum ve Algoritmalar](#deneysel-kurulum-ve-algoritmalar)
6. [Elde Edilen Sayısal Sonuçlar](#elde-edilen-sayısal-sonuçlar)
7. [Görselleştirmeler (300 DPI)](#görselleştirmeler-300-dpi)
8. [Kurumsal Sunum](#kurumsal-sunum)
9. [Sonuç ve Değerlendirme](#sonuç-ve-değerlendirme)

---

## Proje Amacı ve Matematiksel Formülasyon

Finansal portföy optimizasyonu, doğası gereği birbiriyle çatışan iki amacı eşzamanlı olarak ele alan çok amaçlı bir optimizasyon problemidir:

$$\min_{\mathbf{w}} \; f_1(\mathbf{w}) = \sqrt{\mathbf{w}^T \Sigma \mathbf{w}} \qquad \text{(Yıllıklandırılmış Portföy Riski / Oynaklık)}$$

$$\max_{\mathbf{w}} \; f_2(\mathbf{w}) = \mathbf{w}^T \boldsymbol{\mu} \quad \Longleftrightarrow \quad \min_{\mathbf{w}} \; -(\mathbf{w}^T \boldsymbol{\mu}) \qquad \text{(Yıllıklandırılmış Beklenen Getiri)}$$

**Kısıtlar (Açığa Satış Yok / Tam Yatırım Simpleksi):**

$$\sum_{i=1}^{N} w_i = 1, \qquad 0 \le w_i \le 1 \quad \forall i \in \{1, \dots, N\}$$

**Sharpe Oranı ($R_f = 0\%$ bazlı risk-ayarlı getiri ölçütü):**

$$\text{Sharpe}(\mathbf{w}) = \frac{\mathbf{w}^T \boldsymbol{\mu} - R_f}{\sqrt{\mathbf{w}^T \Sigma \mathbf{w}}}$$

Burada $\boldsymbol{\mu} \in \mathbb{R}^{20}$ yıllıklandırılmış beklenen getiri vektörünü (`252` işlem günü), $\Sigma \in \mathbb{R}^{20 \times 20}$ yıllıklandırılmış kovaryans matrisini ve $\mathbf{w} \in \mathbb{R}^{20}$ portföy ağırlık vektörünü temsil eder.

---

## Proje Klasör Yapısı

```text
METASEZGİSEL/
├── main.py                                   # Uçtan uca optimizasyon, görselleştirme ve sunum hattı
├── requirements.txt                          # Python bağımlılıkları
├── .gitignore                                # Python / IDE / sistem yoksayma kuralları
├── README.md                                 # Proje dokümantasyonu ve deneysel sonuçlar
├── BIST30_Portfoy_Optimizasyonu_Sunum.pptx   # 11 slaytlık koyu/kurumsal Türkçe sunum
├── src/
│   ├── __init__.py
│   ├── data_loader.py                        # yfinance veri çekme, temizleme ve results/ önbellekleme
│   ├── optimizers.py                         # NSGA-II, MOPSO ve Analitik Markowitz (SLSQP) referansı
│   ├── metrics.py                            # Max Sharpe, Min Varyans, Kesin 2B HV, IGD, Spacing
│   ├── visualize.py                          # 300 DPI koyu kurumsal grafik üretimi
│   └── create_presentation.py                # python-pptx ile otomatik Türkçe sunum oluşturucu
└── results/
    ├── bist30_prices.csv                     # Önbelleğe alınmış günlük kapanış fiyatları
    ├── bist30_cov_matrix.csv                 # Yıllıklandırılmış kovaryans matrisi
    ├── bist30_stats.json                     # Hisse bazlı yıllık getiri ve oynaklık istatistikleri
    ├── pareto_nsgaii.csv                     # NSGA-II Pareto Front çözümleri ve ağırlıkları
    ├── pareto_mopso.csv                      # MOPSO Pareto Front çözümleri ve ağırlıkları
    ├── algorithm_comparison.csv              # Algoritma performans kıyaslama tablosu
    ├── optimization_summary.json             # Tüm deneysel sonuçların yapılandırılmış özeti
    └── charts/
        ├── 01_pareto_front_comparison.png    # NSGA-II vs. MOPSO Pareto Front (300 DPI)
        ├── 02_max_sharpe_weights.png         # Max Sharpe portföy ağırlık dağılımları (300 DPI)
        ├── 03_performance_comparison.png     # HV, yakınsama, çalışma süresi ve tablo (300 DPI)
        └── 04_bist30_dataset_overview.png    # BIST 30 getiri sıralaması ve korelasyon matrisi (300 DPI)
```

---

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu

```bash
pip install -r requirements.txt
```

### 2. Tüm Boru Hattını Çalıştırma

```bash
python main.py
```

İsteğe bağlı komut satırı parametreleri:

```bash
# Veriyi yfinance üzerinden yeniden çekerek özel popülasyon ve iterasyon ile çalıştırma
python main.py --refresh-data --pop-size 150 --generations 250 --seed 42 --rf 0.0

# Yalnızca sunumu mevcut results/optimization_summary.json verisinden yeniden üretme
python src/create_presentation.py
```

---

## Veri Seti (BIST 30)

- **Kaynak:** Yahoo Finance (`yfinance`, düzeltilmiş günlük kapanış fiyatları)
- **Zaman Aralığı:** `2023-12-07` – `2026-12-07` (**750 işlem günü**, son 3 yıl)
- **Varlık Evreni (20 Likit BIST 30 Hissesi, 10 Sektör):**
  `THYAO.IS`, `TUPRS.IS`, `GARAN.IS`, `AKBNK.IS`, `YKBNK.IS`, `ISCTR.IS`, `BIMAS.IS`, `MGROS.IS`, `KCHOL.IS`, `SAHOL.IS`, `SISE.IS`, `EREGL.IS`, `ASELS.IS`, `TCELL.IS`, `TTKOM.IS`, `FROTO.IS`, `TOASO.IS`, `PGSUS.IS`, `PETKM.IS`, `EKGYO.IS`
- **Ön İşleme:** Eksik veri oran kontrolü, ileri/geri doldurma (`ffill`/`bfill`), basit günlük getirilerin hesaplanması ve `×252` faktörü ile yıllıklandırma.

---

## Deneysel Kurulum ve Algoritmalar

Bilimsel olarak adil bir kıyaslama sağlamak amacıyla her iki algoritma da **aynı popülasyon/sürü boyutu**, **aynı iterasyon sayısı**, **aynı toplam amaç fonksiyonu değerlendirme bütçesi** ve **özdeş başlangıç popülasyonu ($X_0$)** ile çalıştırılmıştır:

| Parametre | Değer |
| :--- | :--- |
| Popülasyon / Sürü Boyutu | `150` |
| İterasyon / Nesil Sayısı | `250` |
| Toplam Amaç Değerlendirmesi | `37.650` (Her iki algoritma için eşit) |
| Başlangıç Popülasyonu | Ortak karma Dirichlet + tek varlık köşe matrisi (`seed = 42`) |
| Kısıt Onarımı | Simpleks projeksiyonu ($w_i \ge 0$, $\sum w_i = 1$) |
| Risksiz Faiz Oranı ($R_f$) | `%0.0` |
| Teorik Referans Sınır | Analitik Markowitz Etkin Sınırı (`SLSQP`, 80 nokta) |
| NSGA-II Operatörleri | İkili turnuva, SBX ($p_c = 0.9, \eta_c = 15$), Polinom Mutasyon ($p_m = 1/20, \eta_m = 20$) |
| MOPSO Operatörleri | Harici Pareto Arşivi (`150`), Yığılma Mesafesi lider seçimi, $w: 0.72 \to 0.35$, $c_1 = c_2 = 1.5$, azalan türbülans mutasyonu |

---

## Elde Edilen Sayısal Sonuçlar

### 1. Algoritma Performans Kıyaslaması

| Metrik | NSGA-II | MOPSO | Üstün Algoritma |
| :--- | :---: | :---: | :---: |
| **Hypervolume (HV)** ↑ | **0.080263** | 0.079571 | **NSGA-II** |
| **Teorik Markowitz HV Oranı** ↑ | **%99.97** | %99.11 | **NSGA-II** |
| **Normalize Hypervolume** ↑ | **0.731432** | 0.725134 | **NSGA-II** |
| **IGD (Analitik Sınıra Uzaklık)** ↓ | **0.004586** | 0.007983 | **NSGA-II** |
| **Spacing (Dağılım Düzenliliği)** ↓ | **0.004671** | 0.005415 | **NSGA-II** |
| **Pareto Çözüm Sayısı** ↑ | 148 | **150** | **MOPSO** |
| **Max Sharpe Oranı** ↑ | **1.9545** | 1.9452 | **NSGA-II** |
| **Min Varyans Riski (Volatilite)** ↓ | **%23.25** | %23.42 | **NSGA-II** |
| **Çalışma Süresi (sn)** ↓ | 6.443 sn | **2.563 sn** | **MOPSO (2.51× hızlı)** |

> **Teorik Markowitz HV Referansı (SLSQP):** `0.080285` (Ortak referans noktası: Risk `%44.72`, Getiri `%24.65`)

### 2. Seçili Optimal Portföylerin Karşılaştırması

| Portföy Stratejisi | Algoritma | Beklenen Getiri | Risk (Volatilite) | Varyans ($\sigma^2$) | Sharpe Oranı | Aktif Hisse ($\ge \%1$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Min Varyans** | NSGA-II | %28.25 | **%23.25** | 0.0541 | 1.215 | 9 |
| **Min Varyans** | MOPSO | %28.95 | %23.42 | 0.0549 | 1.236 | 10 |
| **Max Sharpe** | NSGA-II | %55.64 | **%28.47** | 0.0810 | **1.955** | 4 |
| **Max Sharpe** | MOPSO | %56.23 | %28.90 | 0.0835 | 1.945 | 4 |
| **Max Getiri** | NSGA-II / MOPSO | %75.71 | %43.69 | 0.1909 | 1.733 | 1 (ASELS) |

### 3. Max Sharpe Portföyü Hisse Ağırlık Dağılımı ($\ge \%1$)

| Hisse | Şirket / Sektör | NSGA-II Ağırlığı | MOPSO Ağırlığı |
| :--- | :--- | :---: | :---: |
| **ASELS** | Aselsan (Savunma) | **%44.63** | **%46.87** |
| **TUPRS** | Tüpraş (Enerji) | **%26.27** | **%25.66** |
| **GARAN** | Garanti BBVA (Bankacılık) | **%17.14** | **%16.31** |
| **BIMAS** | BİM Mağazalar (Perakende) | **%11.87** | **%9.95** |
| *Diğer* | *Küçük artık ağırlıklar* | *%0.09* | *%1.21* |

---

## Görselleştirmeler (300 DPI)

### a) NSGA-II vs. MOPSO Pareto Front (Risk vs. Getiri)
![NSGA-II vs MOPSO Pareto Front](results/charts/01_pareto_front_comparison.png)

### b) Maksimum Sharpe Portföyü Hisse Ağırlık Dağılımları
![Max Sharpe Portföy Ağırlıkları](results/charts/02_max_sharpe_weights.png)

### c) Çalışma Süresi, Hypervolume ve Yakınsama Performansı
![Performans Karşılaştırması](results/charts/03_performance_comparison.png)

### d) BIST 30 Veri Seti Profili ve Korelasyon Matrisi
![BIST 30 Veri Seti Profili](results/charts/04_bist30_dataset_overview.png)

---

## Kurumsal Sunum

Proje kapsamında `python-pptx` ile otomatik olarak üretilen koyu/kurumsal temalı, 11 slaytlık Türkçe sunuma ana dizinden ulaşabilirsiniz:

- **`BIST30_Portfoy_Optimizasyonu_Sunum.pptx`**: Kapak, Yönetici Özeti, Markowitz Problem Tanımı, BIST 30 Veri Seti Profili, NSGA-II & MOPSO Metodolojisi, Deneysel Kurulum, 300 DPI gömülü sonuç grafikleri, yatırımcı profilleri tablosu ve sonuç/öneriler slaytlarını içerir.

---

## Sonuç ve Değerlendirme

- **Çözüm Kalitesi (NSGA-II Üstünlüğü):** NSGA-II, teorik Markowitz Hypervolume değerinin **%99.97**'sine ulaşarak analitik etkin sınıra en yüksek yakınsamayı (`IGD = 0.00459`), en homojen Pareto yayılımını (`Spacing = 0.00467`) ve en yüksek Sharpe oranını (`1.9545`) sağlamıştır.
- **Hesaplama Verimliliği (MOPSO Üstünlüğü):** MOPSO, vektörize sürü hız güncellemeleri sayesinde NSGA-II'ye kıyasla **2.51 kat daha hızlı** (`2.56 sn` vs. `6.44 sn`) çalışmış ve buna rağmen teorik etkin sınırın **%99.11**'ini tam arşiv kapasitesiyle (`150` Pareto çözümü) yakalamıştır.
- **Finansal Çeşitlendirme Etkisi:** En düşük oynaklıklı tekil hisse olan `THYAO` (`%31.97` risk, `%11.86` getiri) yerine optimal Min Varyans portföyü ile risk **%23.25**'e düşürülürken beklenen getiri **%28.25**'e yükselmiştir. Max Sharpe portföyü ise düşük korelasyonlu dört farklı sektörü (`ASELS`, `TUPRS`, `GARAN`, `BIMAS`) bir araya getirerek **%28.47** risk düzeyinde **%55.64** yıllık getiri üretmiştir.
