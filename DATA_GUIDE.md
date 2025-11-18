# 📥 Toplu Veri İndirme Rehberi

## 🎯 Amaç

100 farklı hisse senedinin 5 yıllık verilerini önceden indirerek:
- ✅ Her seferinde veri çekmekten kurtulursun
- ✅ API rate limit sorunları olmaz
- ✅ Eğitim çok daha hızlı başlar
- ✅ Offline çalışabilirsin

## 🚀 Kullanım

### 1. Verileri İndir (İlk Seferinde)

```bash
python download_data.py
```

Bu script:
- 100 popüler hisse senedinin verilerini indirir
- 2019-2024 arası 5 yıllık veri çeker
- `data/stocks/` klasörüne kaydeder
- Metadata dosyası oluşturur

**⏱️ Süre**: ~5-10 dakika (100 hisse için)

### 2. Model Eğit

```bash
python main.py
```

Artık `main.py`:
1. Önce `data/stocks/` klasöründe veri arar
2. Bulursa direkt kullanır (saniyeler içinde)
3. Bulamazsa canlı indirir (yavaş)

## 📊 Mevcut Hisseler

İndirilen hisseleri görmek için:

```python
from download_data import list_available_stocks

stocks = list_available_stocks()
print(f"Available: {len(stocks)} stocks")
print(stocks)
```

## 🔧 Config Değiştir

Farklı hisse denemek için `src/config.py`:

```python
TICKER_SYMBOL = "NVDA"  # Tesla yerine NVIDIA
```

## 💡 Özelleştirme

### Farklı hisseler indir:

```python
from download_data import download_bulk_data

# Sadece tech giants
tech_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META']
download_bulk_data(tickers=tech_stocks)
```

### Farklı tarih aralığı:

```python
download_bulk_data(
    start_date="2010-01-01",  # 10 yıllık veri
    end_date="2024-12-31"
)
```

## 📁 Klasör Yapısı

```
data/
├── stocks/           # Ham veriler (100 hisse)
│   ├── AAPL.csv
│   ├── MSFT.csv
│   ├── TSLA.csv
│   └── metadata.json
└── processed/        # İşlenmiş veriler (technical indicators ile)
```

## 🎯 Sonraki Adımlar

1. ✅ Verileri indir: `python download_data.py`
2. ✅ Model eğit: `python main.py`
3. ✅ Sonuçları gör: `python visualize_results.py`
4. 🔄 Farklı hisse dene: Config'i değiştir ve tekrar eğit!
