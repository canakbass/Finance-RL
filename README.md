# 🤖 Finance-RL: Reinforcement Learning Trading Bot

Güçlü bir Reinforcement Learning tabanlı hisse senedi trading sistemi.

## 🎯 Özellikler

- **PPO Algorithm**: Stable-Baselines3 ile güçlü RL
- **Historical Backtesting**: 5-10 yıllık veri üzerinde simulasyon
- **Technical Indicators**: RSI, MACD, Bollinger Bands ve daha fazlası
- **Custom Gym Environment**: Gerçekçi trading ortamı
- **Portfolio Management**: Akıllı pozisyon yönetimi

## 🚀 Hızlı Başlangıç

### ⚠️ Önce Python 3.11 Gerekli!

Bu proje **Python 3.11** ile test edilmiştir. Python 3.13'te PyTorch uyumsuzluğu var.

#### 🔧 Otomatik Kurulum (Windows PowerShell)

```powershell
# Tek komut ile tüm kurulum
.\setup_python311.ps1
```

#### 📖 Manuel Kurulum

```powershell
# 1. Python 3.11.9 İndir ve Kur
# https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe

# 2. Sanal ortam oluştur
py -3.11 -m venv venv311

# 3. Sanal ortamı aktifleştir
.\venv311\Scripts\Activate.ps1

# 4. Bağımlılıkları yükle
pip install -r requirements.txt

# 5. Verileri indir (100 hisse, 5 yıllık - İLK KEZ YAPILACAK!)
python download_data.py

# 6. Model eğit
python main.py

# 7. Sonuçları görselleştir
python visualize_results.py
```

> 💡 **İpucu**: Detaylı kurulum için `PYTHON311_SETUP.md` dosyasına bak!

## 📁 Proje Yapısı

```
Finance-RL/
├── data/              # Historical veriler
├── models/            # Eğitilmiş modeller
├── src/
│   ├── data_fetcher.py    # Veri çekme
│   ├── environment.py     # Trading environment
│   ├── agent.py           # RL Agent
│   └── utils.py           # Yardımcı fonksiyonlar
├── main.py            # Ana eğitim scripti
└── visualize_results.py   # Sonuç görselleştirme
```

## 📊 Nasıl Çalışır?

1. Historical data indirilir (Yahoo Finance)
2. Technical indicators hesaplanır
3. RL agent trading environment'ta eğitilir
4. Backtest yapılır ve sonuçlar görselleştirilir

> 🔬 **Yeni (opsiyonel)**: `scripts/build_factor_dataset.py` + `train_ranker.py` ile
> LightGBM tabanlı bir ranker eğitip PPO agent'ına ek sinyaller sağlayabilirsin.

## 🎓 Model Detayları

- **Algorithm**: Proximal Policy Optimization (PPO)
- **State Space**: Fiyat, Volume, Technical Indicators (30 günlük pencere)
- **Action Space**: [SELL, HOLD, BUY]
- **Reward**: Günlük portfolio değer değişimi

## 📈 Performans

Model eğitildikten sonra detaylı performans metrikleri ve grafikler oluşturulur.
