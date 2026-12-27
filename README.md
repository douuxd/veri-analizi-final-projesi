# Veri Analizi Dersi Final Projesi

Bu repo, **Veri Analizi** dersi final projesi kapsamında geliştirilen **1 sınıflandırma** ve **1 regresyon** makine öğrenmesi çalışmasını, keşifsel veri analizi (EDA) görselleştirmelerini ve model karşılaştırma sonuçlarını içermektedir.

- **Öğrenci:** [Doğukan Fatih Dağdelen]
- **Öğrenci No:** [24430070009]
- **Ders:** Veri Analizi (Dr. Öğr. Üyesi Hüseyin Yanık)

## Proje Yapısı

- `classification_asteroids/` — Sınıflandırma problemi (NASA Asteroit Tehlike Tahmini)
  - `data/near_earth_asteroids_2025.csv`
  - `src/asteroid_classification.py`
  - `figures/`
- `regression_screen_time/` — Regresyon problemi (Gençlerde Ekran Süresi ve Kaygı Skoru Tahmini)
  - `data/teen_screen_time.csv`
  - `src/screen_time_regression.py`
  - `figures/`
- `report/` — Final proje raporu
- `requirements.txt` — Gerekli Python kütüphaneleri

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python classification_asteroids/src/asteroid_classification.py
python regression_screen_time/src/screen_time_regression.py
