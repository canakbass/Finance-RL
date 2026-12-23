# 🚀 Regression-Based Stock Prediction RL System

> **Bu belge bir tasarım notudur, sonuç raporu değildir.** Aşağıdaki MAE, doğruluk, Sharpe ve getiri değerleri
> hedef olarak yazılmıştır; ulaşıldıklarını gösteren bir kayıt yoktur. Bu hattın PPO modeli ve test çıktısı repoda
> bulunmaz. Ölçülmüş sonuçlar ve yöntem sorunları için `README.md` dosyasına bakın. Yatırım tavsiyesi değildir.

## 📖 Felsefe Değişikliği

### ❌ ESKİ SİSTEM (Multistock v2)
- **Problem**: Model sadece "al-tut" stratejileri arasında seçim yapıyordu
- **Action Space**: Discrete (6 sabit strateji)
- **Öğrenme**: "Bull market'te her şey yukarı gider"
- **Sonuç**: Buy & hold ile neredeyse aynı (o zamanki not: +59.21% vs +58.61%; repoda bunu doğrulayan çıktı yok)
- **Risk**: Bear market görmedi, crash'leri tahmin edemez

### ✅ YENİ SİSTEM (Prediction v1)
- **Çözüm**: Model her hisse için **yarınki getiriyi tahmin ediyor**
- **Action Space**: Continuous [-1, 1] per stock (beklenen getiri)
- **Öğrenme**: "Bu pattern düşüş sinyali, kaç!"
- **Hedef**: Gerçek pattern recognition + transfer learning
- **Risk**: 2020 ve 2022 düşüşleri eğitim dönemine dahil

---

## 🎯 Nasıl Çalışıyor?

### 1️⃣ **Model Ne Öğreniyor?**

Her adımda, her hisse için **beklenen getiriyi** tahmin eder:
```python
Action = [-0.3, +0.5, +0.8, -0.1, +0.2]
#         AAPL  MSFT  NVDA   JPM   JNJ
#         ↓     ↑     ↑↑     ↓     ↑
```

**Anlamı:**
- `-0.3` → AAPL %30 düşecek (SATILACAK/KAÇILACAK)
- `+0.8` → NVDA %80 yükselecek (ALINACAK)
- `+0.2` → JNJ %20 yükselecek (ALINACAK ama az)

### 2️⃣ **Tahminler Nasıl Allocation'a Dönüşüyor?**

```python
# Sadece pozitif tahminlere yatırım yap
if prediction > 0:
    allocation = prediction / sum(all_positive_predictions)
else:
    cash += allocation  # Negatif tahmin → Cash'e kaç
```

**Örnek:**
```
Predictions: [-0.3, +0.5, +0.8, -0.1, +0.2]
Positive:    [      +0.5, +0.8,       +0.2]  → Sum = 1.5

Allocations:
  AAPL: 0%      (negative → avoided crash!)
  MSFT: 33.3%   (0.5 / 1.5)
  NVDA: 53.3%   (0.8 / 1.5)
  JPM:  0%      (negative → avoided loss)
  JNJ:  13.3%   (0.2 / 1.5)
  Cash: 0%      (All positive, no need for cash)
```

### 3️⃣ **Reward Sistemi (Multi-Objective)**

```python
# 1. PREDICTION ACCURACY (Core!)
accuracy_reward = (0.1 - MAE) * 100
directional_bonus = directional_accuracy * 5

# 2. PROFIT REWARD
profit_reward = (portfolio_return - inflation) * 100

# 3. RISK-ADJUSTED REWARD
sharpe_component = mean_return / std_return * 2

# 4. CRASH AVOIDANCE BONUS
if stock_crashed_5% AND predicted_negative:
    reward += 3  # Big bonus for avoiding crash!

# TOTAL
reward = 0.5 * (accuracy + directional) + 0.5 * profit + sharpe + crash_bonus
```

**Neden Bu Kadar Karmaşık?**
- Sadece profit olsaydı → "Always buy everything" (bull market bias)
- Sadece accuracy olsaydı → "Perfect predictions, no profit" (over-conservative)
- **Balance** → Hem doğru tahmin, hem para kazan, hem riski yönet!

---

## 📊 Yeni Metrikler

### **Prediction Metrics (Ana Başarı Göstergesi)**

1. **MAE (Mean Absolute Error)**
   - Tek başına yeterli değil: günlük getiriler zaten küçük olduğu için hep 0 tahmin etmek de `<0.02` verebilir
   - Bu yüzden her zaman "hep 0" tahmininin MAE'siyle karşılaştırılmalı
   
2. **Directional Accuracy**
   - `>60%`: Güçlü pattern recognition
   - `50-60%`: Orta
   - `<50%`: Rastgele'den kötü (problem!)

3. **Crash Detection Rate**
   - %5+ düşüş günlerinde kaç tanesini doğru tahmin etti?
   - `>70%`: Mükemmel risk yönetimi
   - `50-70%`: İyi
   - `<50%`: Zayıf downside protection

### **Portfolio Metrics (Sonuç Göstergesi)**

- **Sharpe Ratio**: >2.0 hedefliyoruz
- **Max Drawdown**: Eski modelden daha düşük olmalı
- **Real Return**: Enflasyon-adjusted (2015-2024 → ~%30-40 enflasyon)

---

## 🚀 Kullanım

### 0️⃣ Faktör + Ranker Hazırlığı (Opsiyonel ama önerilir)

```powershell
python scripts/build_factor_dataset.py --tickers AAPL,MSFT,NVDA,JPM,JNJ,TSLA,META,AMZN
python train_ranker.py --factors data/factors.parquet --horizon 1 --save models/ranker_topk.pkl
```

Bu iki adım, PPO agent'ını beslemek için dış sinyaller üretir. LightGBM tabanlı ranker 
günlük "beklenen getiri" skorlarını `logs/predictions/ranker_scores.parquet` dosyasına atar. 
İleride davranış taklidi (behavior cloning) veya ensemble senaryolarında kullanılabilir.

### **1. Eğitim**
```bash
python train_prediction.py
```

**Beklentiler:**
- Varsayılan 1M timesteps (`TOTAL_TIMESTEPS`)
- MAE'nin düşmesi ve directional accuracy'nin artması beklenir (doğrulanmadı)

### **2. Test & Görselleştirme**
```bash
python run_backtest_prediction.py
```

**Ne Göreceksiniz:**
- 6 panel: Portfolio, MAE, Directional Accuracy, Allocation, Scatter plots
- Crash days highlighted (model kaçabildi mi?)
- Prediction vs Actual scatter (line üzerinde olmalı)

### **3. TensorBoard**
```bash
tensorboard --logdir logs/tensorboard_prediction
```

---

## 🔥 Eski vs Yeni Karşılaştırma

| Kriteria | Eski (Multistock v2) | Yeni (Prediction v1) |
|----------|---------------------|---------------------|
| **Action Space** | Discrete (6 strateji) | Continuous (predictions) |
| **Learning** | "Hangi strateji?" | "Yarın ne olur?" |
| **Transfer Learning** | ❌ Stock-specific | Amaçlandı, sınanmadı |
| **Bear Market** | ❌ Görmedi | ✅ 2020, 2022 dahil |
| **Inflation** | ❌ Yok | ✅ Real return |
| **Crash Detection** | ❌ Imkansız | ✅ Reward'da var |
| **Fine Control** | ❌ 6 seçenek | ✅ Continuous |

---

## 💡 Hedefler (ölçülmedi, ulaşıldığına dair kayıt yok)

### **Kısa Vadede (İlk eğitim)**
- MAE: 0.03-0.05 (kabul edilebilir)
- Directional Accuracy: 55-60%
- Return: Buy & hold'dan %2-5 daha iyi
- Sharpe: >2.5

### **Orta Vadede (Fine-tuning)**
- MAE: 0.02-0.03 (iyi)
- Directional Accuracy: 60-65%
- Return: Buy & hold'dan %5-10 daha iyi
- Sharpe: >3.0

### **Uzun Vadede (Hyperparameter tuning)**
- MAE: <0.02 (mükemmel)
- Directional Accuracy: 65-70%
- Return: Buy & hold'dan %10-15 daha iyi
- Sharpe: >3.5

---

## 🛠️ Hyperparameter Tuning İpuçları

### **Eğer MAE yüksek kalıyorsa:**
```python
# config_prediction.py
PREDICTION_WEIGHT = 0.7  # Accuracy'e daha fazla ağırlık
LEARNING_RATE = 0.0001   # Daha yavaş öğren
```

### **Eğer çok conservative ise (hep cash):**
```python
# environment_prediction.py, line 184
if cash_ratio > 0.8:
    cash_penalty = -5  # Daha sert ceza
```

### **Eğer crash'leri kaçırıyorsa:**
```python
# environment_prediction.py, line 164
if actual_returns[i] < -0.05 and predictions[i] < 0:
    downside_bonus += 5  # Daha büyük bonus
```

---

## 📁 Dosya Yapısı

```
src/
  ├── environment_prediction.py  ← Yeni environment (regression-based)
  ├── config_prediction.py       ← Yeni config (prediction settings)
  ├── data_fetcher_multistock.py ← Aynı (veri yükleme)
  
train_prediction.py              ← Yeni training script
run_backtest_prediction.py       ← Yeni backtest script

models/
  ├── ppo_prediction_v1.zip      ← Yeni model (eğitim sonrası)
  ├── ppo_multistock_enhanced_v2.zip  ← Eski model (backup)

logs/
  ├── plots_prediction/          ← Yeni grafikler
  ├── tensorboard_prediction/    ← TensorBoard logs
```

---

## ⚠️ Önemli Notlar

1. **Veri Aralığı**: `download_data.py` 2019-2024 indirir; `config_prediction.py` içindeki `START_DATE` bu hatta kullanılmıyor
2. **Inflation**: %3 yıllık enflasyon varsayımı (real return hesabı için)
3. **Transaction Fee**: %0.1 (gerçekçi)
4. **Modeller**: PPO `.zip` dosyaları repoda yok, `.gitignore` ile dışarıda bırakılıyor

---

## 🎯 Sonraki Adımlar

1. Train model: `python train_prediction.py`
2. Backtest: `python run_backtest_prediction.py`
3. 🔜 Compare with old model
4. 🔜 Test on unseen stocks (TSLA, GOOGL, etc.)
5. 🔜 Hyperparameter optimization
6. 🔜 Ensemble (combine old + new models?)

---

**Başarılar! 🚀**

Model eğitimi başladığında, MAE ve Directional Accuracy metriklerini takip edin.
İlk adımlarda düşük performans normaldir (exploration).
