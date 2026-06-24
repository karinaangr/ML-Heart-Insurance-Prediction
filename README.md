# Prediksi Penyakit Jantung dan Estimasi Biaya Asuransi Menggunakan Machine Learning

Proyek ini merupakan implementasi Machine Learning di bidang kesehatan dan asuransi. Saya melakukan eksplorasi, pra-pemrosesan data, serta perbandingan performa antara model linear (Regresi Logistik & Ridge Regression) dan model non-linier (Jaringan Syaraf Tiruan / ANN) pada dua studi kasus: klasifikasi penyakit jantung dan regresi biaya asuransi.

## Overview Dataset
Saya menggunakan dua dataset yang bersumber dari Kaggle:
1. **Heart Disease Dataset (`heart.csv`)**: 
   * **Ukuran**: 302 baris (setelah deduplikasi) dan 14 kolom.
   * **Target**: Klasifikasi diskrit `0` (sehat) dan `1` (sakit jantung).
2. **Medical Cost Dataset (`insurance.csv`)**: 
   * **Ukuran**: 1.337 baris (setelah deduplikasi) dan 7 kolom.
   * **Target**: Regresi nilai kontinu `charges` untuk estimasi biaya asuransi dalam skala USD.

## Metodologi
* **Preprocessing**: Meliputi penghapusan duplikat data, *One-Hot Encoding* untuk fitur kategorik, dan normalisasi menggunakan `StandardScaler`.
* **Pembagian Data**: Dataset dibagi menjadi 80% untuk *training* dan 20% untuk *testing* (menggunakan *stratified split* pada data klasifikasi).
* **Model yang Digunakan**: Regresi Logistik dan ANN untuk *Heart Disease Dataset*; Ridge Regression dan ANN untuk *Medical Cost Dataset*.

## Hasil dan Kesimpulan
1. **Kasus Klasifikasi (Heart Disease Dataset)**: 
   * Model Regresi Logistik (Akurasi: 85.25%, AUC-ROC: 0.9015) lebih unggul dibandingkan dengan ANN (Akurasi: 81.97%, AUC-ROC: 0.8723).
   * Regresi Logistik lebih baik karena pola hubungan fitur-target pada dataset ini relatif linear dan ukuran dataset yang tergolong kecil membuat ANN rentan mengalami *underfitting*.
2. **Kasus Regresi (Medical Cost Dataset)**:
   * Model Jaringan Syaraf Tiruan / ANN Arsitektur MLP-2 (MAE: 2,955.00 USD, $R^2$: 0.8739) mengungguli model Ridge Regression (MAE: 4,202.58 USD, $R^2$: 0.8050).
   * Hal ini disebabkan karena hubungan antara fitur (seperti BMI dan status merokok) terhadap biaya bersifat nonlinier, sehingga fleksibilitas ANN mampu menangkap interaksi yang kompleks tersebut.
