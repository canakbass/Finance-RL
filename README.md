# Finance-RL

Günlük hisse verisiyle pekiştirmeli öğrenme (PPO) ve derin öğrenme (LSTM, tam bağlantılı ağ) denemeleri. Amaç iki soruya bakmaktı: ertesi günün getirisi tahmin edilebilir mi ve bu tahminle al-tut stratejisi geçilebilir mi?

**Kısa cevap: bu repoda bunu gösteren bir kanıt yok.** Kayıtlı iki LSTM modelinin yön doğruluğu %50 civarında, kayıtlı tek geriye dönük test grafiği de zararla bitiyor. Repo, çalışan bir alım-satım sistemi değil, bir öğrenme projesi olarak duruyor.

> **Yatırım tavsiyesi değildir.** Kodlar eğitim amaçlıdır; gerçek parayla kullanılmamalıdır.

## Kayıtlı sonuçlar

LSTM ve tam bağlantılı ağ sonuçları `models/*_final.pth` içindeki eğitim geçmişinden okundu:

| Model | Epoch | Test örneği | Yön doğruluğu: son epoch | Epoch'lar arası aralık |
|---|---|---|---|---|
| Çoklu hisse LSTM (`lstm_prediction`) | 500 | 1355 | %50,9 | %48,3–50,9 |
| NVDA LSTM (`nvda_lstm`) | 2000 | 271 | %50,9 | %45,8–56,1 |
| Tam bağlantılı ağ (`supervised_prediction`) | 100 | 1355 | %53,6 | %49,1–55,0 |

- Tablo örnek bazındadır. Kayıttaki değerler yığın ortalamasıdır ve küçük son yığına fazla ağırlık verir. Örneğin NVDA için kayıtta %61,5 yazar, ama 271 örnek 256 ve 15'lik iki yığına bölündüğünden gerçek karşılığı 138/271, yani %50,9'dur.
- Tam bağlantılı ağın %53,6'sı bir başarı kanıtı sayılmamalı: "hep aynı yönü söyle" gibi basit bir tahminle karşılaştırılmadı ve beş hissenin aynı günleri birbirinden bağımsız değil.
- Yön doğruluğu, ölçeklenmiş hedefin işaretine göre hesaplanır; yani "yükseldi/düştü" değil, "ortalamanın üstünde/altında" demektir.
- NVDA modelinin test MAE'si 2000 epoch boyunca neredeyse hiç değişmiyor (ölçekli 0,675–0,677). Eğitim hatası da belirgin biçimde düşmüyor; model kullanılabilir bir örüntü öğrenmemiş görünüyor.
- `momentum_scanner_results.png`: kural tabanlı momentum stratejisi 2022–2024 arasında 10.000 $'ı sıfıra yakın bir değere indiriyor. Kodda her alımda paranın %2'sini yok eden bir hata vardı. Hata düzeltildi, ancak grafik düzeltmeden öncesine ait ve test gerçek veriyle yeniden çalıştırılmadı; stratejinin asıl sonucu bilinmiyor.
- PPO modelleri (`.zip`) ve sonuçları repoda yok; onlar için bir başarı iddiası yapılamaz.

## Yöntemdeki bilinen sorunlar

Yeni bir sonuç üretmeden önce bunların bilinmesi gerekir.

- **Test verisiyle model seçimi.** LSTM ve tam bağlantılı ağ eğitimlerinde "en iyi model" test hatasına göre kaydediliyor, öğrenme oranı da test kaybına göre ayarlanıyor. Ayrı bir doğrulama bölümü yok, bu yüzden test sonuçları iyimser taraftadır. `train_ranker.py` da erken durdurmayı ve raporladığı ölçümü aynı bölümde yapıyor.
- **Ölçekleyici test verisine de oturtuluyor.** Bu eğitimlerde test kümesi kendi ortalama ve standart sapmasıyla ölçekleniyor. Eğitim sırasında yazılan test MAE'si bu nedenle ölçeklidir ve %2 gibi eşiklerle karşılaştırılamaz.
- **PPO ortamında normalizasyon sızıntısı (düzeltildi).** `TradingEnv` test dönemini, o dönemin tamamının istatistikleriyle normalize ediyordu. Artık `main.py` ve `run_backtest.py` eğitim istatistiklerini kullanıyor.
- **Eğitim içi sinyal.** `train_ranker.py` tahminleri eğitim günleri dahil bütün tarihler için kaydeder. Bunları PPO'ya girdi yapmak sızıntı olur. Şu an hiçbir betik bu dosyayı okumuyor.
- **RSI, MACD ve Bollinger durumda yok.** `src/data_fetcher.py` bunları hesaplıyor, fakat `TradingEnv` sütun adlarını küçük harfle aradığı için (`rsi` ile `RSI_14`) ajana ulaşmıyorlar. Ajan fiyat, hacim, getiri, oynaklık ve hareketli ortalamaları görüyor.
- **İşlem maliyeti her yerde yok.** `src/config.py`'de komisyon 0; LSTM ve tam bağlantılı ağ testleri de komisyon düşmüyor. Çoklu hisse PPO ortamları %0,1 kullanıyor.
- **Hisse seçimi yanlılığı.** Liste bugünün büyük ve popüler şirketlerinden elle seçildi; al-tut sonuçları da bu yüzden yüksek çıkar.
- **Kapanışta sinyal, kapanışta işlem.** Momentum tarayıcı aynı günün kapanışıyla hem sinyal üretip hem işlem yapıyor.

Özellik ve hedef kurulumunda doğrudan gelecek bilgisi kullanımı bulunmadı: pencereler tahmin gününden önce bitiyor, eğitim/test bölmesi zaman sırasına göre yapılıyor. En temiz hat tek hisse PPO hattıdır (`src/single_stock_*.py`); ölçekleyici yalnız eğitim bölümüne oturur.

## Kurulum

Python 3.11 önerilir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_data.py          # hisseleri data/stocks/ altına indirir (2019-2024)
```

Fiyat verisi (CSV) repoda yoktur. NVDA LSTM betikleri veriyi kendileri indirir, `main.py` CSV yoksa canlı indirmeye geçer; diğerleri önce `download_data.py` ister. Windows'ta çıktıyı dosyaya yönlendirirken emoji yüzünden `UnicodeEncodeError` alınırsa önce `$env:PYTHONUTF8=1` ayarlayın. Windows için ayrıntılı kurulum: `PYTHON311_SETUP.md`.

## Betikler

Komutlar repo kökünden çalıştırılır.

| Hat | Eğitim | Test |
|---|---|---|
| Tek hisse al/sat/bekle, PPO | `main.py` | `run_backtest.py`, `visualize_results.py`, `detailed_analysis.py` |
| Çoklu hisse, 6 hazır strateji, PPO | `train_multistock.py` | `run_backtest_multistock.py`, `test_unseen_stock.py` |
| Çoklu hisse getiri tahmini, PPO | `train_prediction.py`, `train_prediction_fast.py` | `run_backtest_prediction.py`, `quick_accuracy_check.py` |
| Aynısı, yön cezalı (v2) | `train_prediction_v2.py` | `run_backtest_prediction_v2.py` |
| Tek hisse getiri tahmini, PPO | `train_prediction_single.py` | `run_backtest_prediction_single.py` |
| Tam bağlantılı ağ | `train_supervised_prediction.py` | `test_supervised_model.py`, `test_simple_prediction.py` |
| LSTM (çoklu / NVDA) | `train_lstm_prediction.py`, `train_single_stock_lstm.py` | `test_nvda_lstm_backtest.py` (yalnız NVDA) |
| LightGBM sıralayıcı | `scripts/build_factor_dataset.py`, `train_ranker.py` | betiğin kendi doğrulama çıktısı |
| Kural tabanlı momentum | yok | `momentum_scanner.py` |

`test_*.py` dosyaları birim testi değildir; elle çalıştırılan değerlendirme betikleridir.

```
src/        ortamlar, veri yükleyiciler, ayarlar (config*.py)
scripts/    faktör veri kümesi üretimi
models/     eğitilmiş LSTM ve tam bağlantılı ağ dosyaları (.pth)
docs/       tek hisse hattının tasarım notu
data/       indirilen veriler (yalnız metadata.json izlenir)
```

`.pth` dosyaları `weights_only=False` ile, yani pickle olarak yüklenir. Yalnız güvendiğiniz kaynaktan gelen model dosyalarını açın.

## Çalışmayan parçalar

- `src/test_model.py`: başka bir projeden uyarlanmış; burada bulunmayan `StockTradingEnv` sınıfını ve `models/dqn_stock` dosyasını arıyor.
- `src/single_stock_cnn.py`: tanımlı ama kullanılmıyor; `train_prediction_single.py` CNN değil `MlpPolicy` ile eğitiyor.
- `stock_prediction_cnn`: `.gitmodules` kaydı olmayan bir alt repo bağlantısı, bu yüzden klonlayınca boş gelir.

İlgili notlar: `DATA_GUIDE.md` (veri indirme), `PREDICTION_MODEL_README.md` (tahmin hattının tasarımı ve hedefleri), `docs/single_stock_pipeline.md`.
