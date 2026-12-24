# Credit Risk & Loan Default Prediction

Model machine learning yang memprediksi **probabilitas gagal bayar (PD)** pemohon pinjaman, lalu mengubahnya menjadi **keputusan persetujuan kredit yang memaksimalkan laba**, lengkap dengan penjelasan alasan di balik tiap prediksi dan demo interaktif.

> **Demo live:** https://chrisimana-credit-risk-loan-default-prediction.streamlit.app/

---

## Proyek ini tentang apa?

Pemberi pinjaman harus memutuskan apakah setiap permohonan disetujui. Menyetujui peminjam yang gagal bayar menimbulkan kerugian pokok, sedangkan menolak peminjam yang sebenarnya lancar berarti kehilangan pendapatan bunga. Proyek ini menjawab empat pertanyaan:

1. **Seberapa besar kemungkinan** seorang pemohon gagal bayar? → model yang menghasilkan PD terkalibrasi.
2. **Apa keputusannya?** → kebijakan persetujuan berbasis ekspektasi laba, dibandingkan dengan kebijakan sederhana.
3. **Mengapa** model memberi skor itu? → interpretasi SHAP.
4. **Dapatkah hasilnya dipercaya?** → uji kewajaran data, uji ablasi fitur, dan pemeriksaan keadilan antar-kelompok.

## Mengapa pendekatannya begini?

| Keputusan | Alasan |
|---|---|
| **Kalibrasi dan log loss** sebagai fokus tuning | PD dipakai langsung untuk menghitung ekspektasi laba, sehingga angka probabilitasnya harus akurat, bukan sekadar benar urutannya. |
| **Tanpa pembobotan kelas atau SMOTE** | Teknik itu menggeser probabilitas. Pada data ini pembobotan tidak menambah kemampuan memeringkat dan menaikkan log loss dari 0,203 ke 0,264. |
| **Kebijakan titik impas per pinjaman** | Pinjaman berbunga tinggi dapat menanggung PD lebih tinggi. Batas `PD ≤ rH / (rH + LGD)` memperhitungkan hal ini, berbeda dengan satu cutoff tetap. |
| **Uji ablasi fitur** | `loan_grade` dan `loan_int_rate` ditetapkan oleh pemberi pinjaman sendiri; diukur seberapa besar model bergantung pada keduanya, dan pada usia yang sensitif. |
| **Uji kewajaran data** | Pola yang terlalu rapi pada data (lihat catatan di bawah) diperiksa secara eksplisit, bukan diabaikan. |
| **Analisis sensitivitas** | Dataset tidak memuat tenor dan nilai pemulihan, jadi LGD dan lama bunga hanyalah asumsi. Kesimpulan diuji pada berbagai nilai asumsi tersebut. |
| **SHAP** | Penjelasan prediksi diperlukan untuk memeriksa logika model dan untuk menyampaikan alasan penolakan kepada pemohon. |

## Data

*Credit Risk Dataset* (Kaggle): 32.580 permohonan pinjaman dengan 12 kolom (profil peminjam, karakteristik pinjaman, dan status gagal bayar). Setelah menghapus duplikat dan nilai yang mustahil (usia di atas 100 tahun, masa kerja yang tidak masuk akal), tersisa 32.409 baris dengan 21,9% gagal bayar. Nilai kosong pada `loan_int_rate` dan `person_emp_length` diisi median di dalam pipeline, disertai kolom penanda "kosong".

## Hasil

Dievaluasi pada test set (6.482 pemohon) yang tidak dipakai untuk memilih model, parameter, maupun cutoff:

| Metrik | XGBoost (tuned) | Logistic Regression |
|---|---|---|
| ROC-AUC | **0,953** | 0,870 |
| Gini | **0,907** | 0,740 |
| KS | **0,767** | 0,590 |
| PR-AUC | **0,912** | 0,703 |
| Log loss | **0,181** | 0,349 |
| Brier score | **0,050** | 0,107 |

![Evaluasi model](images/evaluation.png)

Probabilitas model terkalibrasi baik, dan default rate aktual turun monoton dari desil risiko 1 ke desil 10 (dua desil teratas menangkap ±80% seluruh gagal bayar):

![Analisis desil](images/deciles.png)

### Kebijakan persetujuan

Dengan asumsi ilustratif (LGD 60%, bunga diperhitungkan 1 tahun), pada test set:

| Kebijakan | Tingkat persetujuan | Bad rate | Total laba |
|---|---|---|---|
| Setujui semua pemohon | 100% | 21,9% | -4,32 juta USD |
| Cutoff PD tetap (21%) | 76,1% | 4,7% | 3,25 juta USD |
| **Titik impas per pinjaman** | 72,0% | **4,0%** | **3,30 juta USD** |
| Oracle (batas atas hipotetis) | 78,1% | 0% | 5,00 juta USD |

![Perbandingan kebijakan](images/policy_profit.png)

Kebijakan titik impas tetap unggul atas "setujui semua" pada semua kombinasi LGD (30-90%) dan lama bunga (1-3 tahun) yang diuji.

### Faktor yang paling memengaruhi risiko

![SHAP summary](images/shap_summary.png)

Grade pinjaman, beban pinjaman (rasio pinjaman terhadap pendapatan), pendapatan, status tempat tinggal, dan suku bunga adalah pendorong terkuat. Tanpa `loan_grade` dan `loan_int_rate`, ROC-AUC turun 0,045 (model tetap kuat); tanpa usia, performa praktis tidak berubah.

## Catatan penting: data kemungkinan sintetis

Seluruh pemohon penyewa dengan beban pinjaman di atas 30% pendapatan (2.339 pinjaman) berstatus gagal bayar, tanpa pengecualian. Pola setegas ini hampir mustahil pada data kredit nyata, sehingga performa model (ROC-AUC 0,95) jauh lebih tinggi daripada yang lazim dicapai pada data kredit nyata. **Hasil proyek ini sebaiknya dibaca sebagai demonstrasi metode, bukan tolok ukur performa produksi.**

![Uji kewajaran](images/sanity_check.png)

## Aplikasi demo

Aplikasi Streamlit menerima data pemohon, lalu menampilkan PD, PD titik impas pinjaman tersebut, ekspektasi laba, keputusan (disetujui atau ditolak), dan faktor yang paling memengaruhi estimasi. Asumsi LGD dan lama bunga dapat diubah di panel samping. Tersedia dua contoh pemohon untuk dicoba langsung.

## Struktur repositori

```
.
├── Credit_Risk_Loan_Default.ipynb   # analisis lengkap: data → model → kebijakan → SHAP
├── app.py                           # aplikasi demo Streamlit
├── features.py                      # feature engineering (dipakai notebook dan aplikasi)
├── requirements.txt                 # dependensi aplikasi (versi disematkan)
├── data/
│   └── credit_risk_dataset.csv
├── models/
│   ├── credit_pipeline.joblib       # pipeline terlatih (preprocessing + model)
│   └── meta.json                    # skema input, asumsi kebijakan, metrik test
└── images/                          # gambar untuk README
```

## Cara menjalankan

```bash
git clone https://github.com/Chrisimana/credit-risk-loan-default-prediction
cd REPO
python -m venv .venv
.venv\Scripts\activate            # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

**Menjalankan ulang analisis:** pasang paket tambahan (`pip install ipykernel shap optuna lightgbm matplotlib seaborn`), buka notebook, pilih kernel `.venv`, lalu **Run All** (±3 menit). Folder `models/` dan `images/` akan terisi ulang, dan `requirements.txt` diperbarui sesuai versi library yang dipakai.

**Deploy ke Streamlit Community Cloud:** buka [share.streamlit.io](https://share.streamlit.io), pilih *New app*, arahkan ke repositori ini dengan *Main file path* `app.py`, pilih Python 3.12 atau 3.13 pada *Advanced settings*, lalu *Deploy*.

> Berkas `models/credit_pipeline.joblib` dibuat dengan scikit-learn 1.8.0 dan XGBoost 3.4.1. Versi lain dapat gagal memuatnya, itulah sebabnya `requirements.txt` menyematkan versi.

## Keterbatasan

- **Asal data:** dokumentasi dataset terbatas, dan terdapat indikasi struktur sintetis (lihat catatan di atas).
- **Bias seleksi (*reject inference*):** data hanya memuat pinjaman yang pernah disetujui, sehingga hasil pemohon yang ditolak tidak terlihat.
- **Tenor dan pemulihan tidak tersedia:** LGD dan lama bunga adalah asumsi, jadi angka laba bersifat ilustratif.
- **Tidak ada dimensi waktu:** validasi *out-of-time* tidak dapat dilakukan dan kondisi ekonomi tidak tercermin.
- **Fitur hasil penilaian internal:** `loan_grade` dan `loan_int_rate` ditetapkan pemberi pinjaman.
- **Keadilan:** pemeriksaan antar-kelompok bersifat deskriptif dan terbatas pada usia dan status tempat tinggal. Penerapan nyata memerlukan tinjauan kepatuhan regulasi.

## Pengembangan lanjutan

Scorecard tradisional (WoE dan *binning*) sebagai pembanding, estimasi LGD dan EAD untuk *expected loss* penuh, interval kepercayaan metrik dengan *bootstrap*, serta *reject inference* dan validasi *out-of-time* bila data bertanggal tersedia.

## Kredit

Dataset: *Credit Risk Dataset* (Kaggle). Library: scikit-learn, XGBoost, LightGBM, Optuna, SHAP, Streamlit.

## Lisensi

Kode pada repositori ini berlisensi [MIT](LICENSE.md). Model dilatih sendiri dalam proyek ini, tetapi pemakaiannya tetap mengikuti ketentuan sumber data yang digunakan.
