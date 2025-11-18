# Python 3.11 Kurulum ve Ortam Hazırlama Rehberi

## 🎯 Adım 1: Python 3.11 İndir

1. **Python 3.11.9** indir (en stabil versiyon):
   - Link: https://www.python.org/downloads/release/python-3119/
   - Windows için: "Windows installer (64-bit)" seç
   - İndirme linki: https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe

2. **Kurulum Sırasında DİKKAT:**
   - ✅ "Add Python 3.11 to PATH" işaretle
   - ✅ "Install for all users" seç
   - Kurulum klasörü: `C:\Python311` (veya default)

## 🎯 Adım 2: Sanal Ortam Oluştur

Kurulum bittikten sonra bu komutları çalıştır:

```powershell
# Python 3.11'in yolunu kontrol et
py -3.11 --version

# Eğer py komutu çalışmazsa:
C:\Python311\python.exe --version

# Sanal ortam oluştur
py -3.11 -m venv venv311

# VEYA
C:\Python311\python.exe -m venv venv311

# Sanal ortamı aktifleştir
.\venv311\Scripts\Activate.ps1
```

## 🎯 Adım 3: Bağımlılıkları Yükle

```powershell
# Sanal ortam aktifken
pip install --upgrade pip
pip install -r requirements.txt
```

## 🎯 Adım 4: Projeyi Çalıştır

```powershell
# Model eğit (backtest ile birlikte)
python main.py

# VEYA sadece backtest
python run_backtest.py

# VEYA görselleştirme
python visualize_results.py
```

---

## ⚠️ Sorun Yaşarsan

### PowerShell Script Hatası
Eğer `Activate.ps1` çalışmazsa:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Python bulunamıyor
```powershell
# Python 3.11'in tam yolunu kullan
C:\Python311\python.exe -m venv venv311
```

### Pip yavaş
```powershell
# PyPI mirror kullan
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 🎉 Kurulum Tamamlandıktan Sonra

Başarılı kurulumu doğrula:
```powershell
python --version   # Python 3.11.9 görmeli
pip list           # Yüklü paketleri listele
```

Sonra projeyi çalıştır:
```powershell
python main.py
```

Bu sefer backtest sorunsuz çalışacak! 🚀
