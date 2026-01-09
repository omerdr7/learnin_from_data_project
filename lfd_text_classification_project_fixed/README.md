# Learning from Data – Final Project (Text Classification)

Bu proje, **Project Gutenberg** üzerinden web scraping ile veri toplayıp **çok sınıflı metin sınıflandırma** (author identification) problemi çözer.

## Problem Tanımı
- Görev: Bir metin parçasının hangi yazara ait olduğunu sınıflandırmak (**multi-class classification**).
- Sınıflar: `austen`, `twain`, `dickens` (istersen `src/lfd_classifier/config.py` içinden artırabilirsin).

## Proje Yapısı
- `scrape_and_build_dataset.py` → Gutenberg’den kitap indirir, temizler, chunk’lara böler, `dataset.csv` ve train/val/test split üretir.
- `train.py` → 5-fold CV + GridSearch ile birden fazla modeli eğitir; rapor ve grafik üretir.
- `predict.py` → Kaydedilen **best_model** ile tek metin üzerinde tahmin yapar.
- `reports/` → confusion matrix, learning curve, classification report, error analysis vb.

## Kurulum
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Çalıştırma (Uçtan Uca)
### 1) Veri çekme + dataset oluşturma
```bash
python scrape_and_build_dataset.py --min_samples 2000
```

### 2) Eğitim + değerlendirme
```bash
python train.py
```

### 3) Tahmin
```bash
python predict.py --text "It is a truth universally acknowledged, that a single man..."
```

## Modeller (En az 4 yaklaşım)
`train.py` şu yaklaşımları eğitir ve karşılaştırır:
1. `logreg_tfidf` → Logistic Regression + TF-IDF
2. `linearsvm_tfidf` → Linear SVM + TF-IDF
3. `nb_bow` → Multinomial Naive Bayes + Bag-of-Words
4. `rf_stylometry` → RandomForest + **Custom (Stylometric) Features**
5. `mlp_w2v` → **MLP (Neural Net)** + Word2Vec ortalama embedding

## Feature Engineering
- BoW: `CountVectorizer`
- TF-IDF: `TfidfVectorizer`
- Embedding: `gensim.Word2Vec` ile train edip ortalama vektör
- Custom: Stylometric özellikler (cümle uzunluğu, noktalama oranı, function-word frekansları vb.)

## Çıktılar
- `models/`:
  - Her model için: `<model_name>.joblib`
  - En iyi model: `best_model.joblib`
- `reports/`:
  - `model_comparison__val_test.csv`
  - Her model için `*_report.txt`, `*_error_analysis.txt`
  - `figures/` altında confusion matrix + learning curve PNG’leri

## Beklenen Çıktı
Aşağıdaki gibi bir akış görmelisin (örnek):
- `scrape_and_build_dataset.py` çalışınca:
  - `data/processed/dataset.csv` oluşur (örn. `rows>=2000 (dengelemeye göre 2001 gibi biraz fazla olabilir)`)
  - `data/processed/splits/train.csv`, `val.csv`, `test.csv` oluşur
- `train.py` çalışınca:
  - `models/` altında 5 adet model dosyası + `best_model.joblib`
  - `reports/model_comparison__val_test.csv` oluşur
  - `reports/figures/` altında her model için:
    - `*_val_confusion.png`, `*_test_confusion.png`
    - `*_learning_curve.png`

Konsol örneği (değerler değişebilir):
```
Loaded splits: train=1400 val=300 test=300
Training models with 5-fold CV + grid search (scoring=f1_macro)...
Saved trained models and CV tables to: models
Evaluating saved models on val/test...
Saved reports/figures to: reports
Best model (by VAL f1_macro): linearsvm_tfidf
Saved: models/best_model.joblib
```

## Notlar / İpuçları
- Dataset boyutu düşük kalırsa `src/lfd_classifier/config.py` içinden her author için daha fazla Gutenberg kitap ID’si ekle.
- Scraping yaparken Gutenberg kullanım koşullarına uy.
- Daha güçlü modeller için TF-IDF n-gram aralığı / parametre gridleri genişletilebilir.

## Lisans
MIT