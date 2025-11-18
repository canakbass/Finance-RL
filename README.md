# 🤖 Finance-RL: Reinforcement Learning Trading Bot

Güçlü bir Reinforcement Learning tabanlı hisse senedi trading sistemi.

## 🎯 Özellikler

- **PPO Algorithm**: Stable-Baselines3 ile güçlü RL
- **Historical Backtesting**: 5-10 yıllık veri üzerinde simulasyon
- **Technical Indicators**: RSI, MACD, Bollinger Bands ve daha fazlası
- **Custom Gym Environment**: Gerçekçi trading ortamı
- **Portfolio Management**: Akıllı pozisyon yönetimi

## 🚀 Hızlı Başlangıç

```bash
# Bağımlılıkları yükle
pip install -r requirements.txt

# Veri çek ve model eğit
python main.py

# Sonuçları görselleştir
python visualize_results.py
```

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

## 🎓 Model Detayları

- **Algorithm**: Proximal Policy Optimization (PPO)
- **State Space**: Fiyat, Volume, Technical Indicators (30 günlük pencere)
- **Action Space**: [SELL, HOLD, BUY]
- **Reward**: Günlük portfolio değer değişimi

## 📈 Performans

Model eğitildikten sonra detaylı performans metrikleri ve grafikler oluşturulur.
