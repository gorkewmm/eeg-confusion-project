# EEG tabanlı öğrenci karmaşıklığı tahmini

Öğrencilerin video izlerken kaydedilen EEG özellikleri ve demografik bilgilerle **karışık / karışık değil** ikili sınıflandırması yapan **CNN + çift yönlü LSTM (BiLSTM)** projesi. Eğitim ve değerlendirme **TensorFlow / Keras** ile yapılır.

---

## İçindekiler

- [Özet](#özet)
- [Veri seti](#veri-seti)
- [Kurulum](#kurulum)
- [Çalıştırma](#çalıştırma)
- [Çıktılar](#çıktılar)
- [Proje yapısı](#proje-yapısı)
- [Model özeti](#model-özeti)
- [Notlar](#notlar)

---

## Özet

| Öğe | Açıklama |
|-----|----------|
| **Görev** | İkili sınıflandırma (`user-definedlabeln`) |
| **Girdi** | Birleştirilmiş EEG + demografi özellikleri (ölçeklenmiş, `17×1` tensör) |
| **Kayıp** | Binary crossentropy |
| **Çıktı** | Sigmoid olasılık → `0.5` eşik ile sınıf |

---

## Veri seti

Kaynak ve indirme: **[Confused EEG – Kaggle](https://www.kaggle.com/datasets/wanghaohan/confused-eeg)**

Bu depoda beklenen dosyalar:

- `EEG_data.csv`
- `demographic_info.csv`

Bağlantı ayrıca `myDataset.txt` içinde de saklanmıştır.

---

## Kurulum

**Önerilen:** Python **3.10** veya **3.11** (TensorFlow uyumluluğu için; Windows’ta güncel TF sürümünü kullanın).

```bash
cd archive
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Çalıştırma

Tüm komutlar `archive` kök dizininde, CSV dosyaları ile aynı yerde çalıştırılmalıdır (`config.py` göreli yollar kullanır).

### Model eğitimi

```bash
python train.py
```

- En iyi doğrulama doğruluğuna göre ağırlıklar **`best_model.h5`** olarak kaydedilir.
- Eğitim eğrileri **`training_curves.png`** olarak üretilir.

### Test kümesinde değerlendirme

Önce eğitilmiş `best_model.h5` dosyasının mevcut olduğundan emin olun.

```bash
python evaluate.py
```

Üretilen görseller ve konsolda özet metrikler (ör. doğruluk, ROC-AUC, PR-AUC, F1, MCC vb.) görüntülenir.

---

## Çıktılar

| Dosya | Kaynak |
|--------|--------|
| `best_model.h5` | `train.py` — ModelCheckpoint |
| `training_curves.png` | `train.py` — doğruluk / kayıp grafikleri |
| `confusion_matrix.png` | `evaluate.py` |
| `roc_curve.png` | `evaluate.py` |
| `pr_curve.png` | `evaluate.py` |

---

## Proje yapısı

```
archive/
├── README.md
├── requirements.txt
├── myDataset.txt          # Veri seti URL’si
├── config.py              # Yollar, hiperparametreler, INPUT_SHAPE
├── data_loader.py         # Birleştirme, one-hot, ölçekleme, train/test bölünmesi
├── model.py               # CNN–BiLSTM mimarisi
├── train.py               # Eğitim + eğri grafikleri
├── evaluate.py            # Metrikler ve ROC / PR
├── EEG_data.csv           # (veri setinden indirilir)
└── demographic_info.csv   # (veri setinden indirilir)
```

---

## Model özeti

1. **Conv1D** (64 filtre) → BN → **Conv1D** (128) → BN → **MaxPooling1D** → Dropout  
2. **Bidirectional LSTM** (128) → Dropout  
3. **GlobalAveragePooling1D** → **Dense(64)** → Dropout → **Dense(1, sigmoid)**

Hiperparametreler `config.py` içindedir (`BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`, `TEST_SIZE`, vb.). Eğitimde **Adam**, üstel öğrenme oranı azaltımı, **EarlyStopping** ve **ModelCheckpoint** kullanılır.

---

## Notlar

- HDF5 (`.h5`) kaydı için Keras uyarısı çıkabilir; daha yeni Keras sürümleri `.keras` formatını önerir — mevcut kod `best_model.h5` ile uyumludur.
- `evaluate.py` içindeki bazı konsol çıktıları Türkçe karakter yerine ASCII kullanımı için İngilizce başlık kullanabilir (Windows kod sayfası).
- Akademik raporda veri bölünmesinin **satır bazlı** olduğu ve aynı konunun hem eğitim hem testte görünebileceği isteğe bağlı olarak tartışılabilir.

---

## Lisans ve atıf

Dönem projesi kapsamında hazırlanmıştır. Veri seti **wanghaohan / Confused EEG** Kaggle kaynağına aittir; yayında veri sahibinin koşullarına uyun.
