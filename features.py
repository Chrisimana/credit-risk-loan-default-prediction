"""Fungsi pendukung untuk proyek Credit Risk & Loan Default Prediction.

Dipakai bersama oleh notebook dan aplikasi Streamlit agar logika
feature engineering identik saat training dan saat prediksi.
"""
import numpy as np
import pandas as pd

GRADE_ORDER = ['A', 'B', 'C', 'D', 'E', 'F', 'G']      # A = risiko terendah, G = tertinggi


def add_features(df):
    """Feature engineering baris-per-baris (tidak memakai statistik seluruh data,
    sehingga aman dari data leakage)."""
    df = df.copy()
    df['loan_percent_income'] = df['loan_amnt'] / df['person_income']
    df['log_income'] = np.log1p(df['person_income'])
    df['grade_num'] = df['loan_grade'].map({g: i for i, g in enumerate(GRADE_ORDER, start=1)})
    df['emp_to_age'] = df['person_emp_length'] / df['person_age']
    df['hist_to_age'] = df['cb_person_cred_hist_length'] / df['person_age']
    return df


def _split_cat_name(rest, cat_cols):
    """'person_home_ownership_RENT' -> ('person_home_ownership', 'RENT')."""
    matches = [c for c in cat_cols if rest.startswith(c + '_')]
    if not matches:
        return None, rest
    col = max(matches, key=len)
    return col, rest[len(col) + 1:]


def pretty_feature_names(feature_names, cat_cols):
    """Nama fitur hasil ColumnTransformer -> nama yang mudah dibaca.

    'num__loan_int_rate' -> 'loan_int_rate'
    'cat__person_home_ownership_RENT' -> 'person_home_ownership = RENT'
    'num__missingindicator_loan_int_rate' -> 'loan_int_rate kosong'
    """
    names = []
    for name in feature_names:
        kind, rest = name.split('__', 1)
        if kind == 'num':
            names.append(rest[len('missingindicator_'):] + ' kosong' if rest.startswith('missingindicator_') else rest)
        else:
            col, cat = _split_cat_name(rest, cat_cols)
            names.append(f'{col} = {cat}' if col else rest)
    return names


def instance_labels(feature_names, cat_cols, raw_row, encoded_row):
    """Label fitur untuk SATU pemohon, dengan nilai aslinya (bukan nilai ter-scaling).

    Numerik: 'loan_int_rate = 16.02' | kategori aktif: 'person_home_ownership = RENT'
    Kategori tidak aktif: 'person_home_ownership ≠ OWN' | indikator: 'loan_int_rate kosong = tidak'
    """
    labels = []
    for name, value in zip(feature_names, encoded_row):
        kind, rest = name.split('__', 1)
        if kind == 'num':
            if rest.startswith('missingindicator_'):
                labels.append(rest[len('missingindicator_'):] + ' kosong = ' + ('ya' if value >= 0.5 else 'tidak'))
            else:
                v = raw_row[rest]
                labels.append(f'{rest} = {float(v):g}' if pd.notna(v) else f'{rest} = kosong')
        else:
            col, cat = _split_cat_name(rest, cat_cols)
            sign = '=' if value >= 0.5 else '≠'
            labels.append(f'{col} {sign} {cat}' if col else rest)
    return labels
