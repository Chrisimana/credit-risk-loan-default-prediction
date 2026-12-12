import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from features import add_features, instance_labels

st.set_page_config(page_title='Credit Risk Predictor', page_icon='🏦', layout='wide')


@st.cache_resource
def load_artifacts():
    model = joblib.load('models/credit_pipeline.joblib')
    clf = model.named_steps['model']
    clf.set_params(n_jobs=1)                      # batasi thread agar hemat memori di server kecil
    clf.get_booster().set_param({'nthread': 1})
    with open('models/meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


model, meta = load_artifacts()
schema = meta['schema']

GROUPS = {
    'Profil peminjam': ['person_age', 'person_income', 'person_home_ownership', 'person_emp_length',
                        'cb_person_default_on_file', 'cb_person_cred_hist_length'],
    'Pinjaman': ['loan_amnt', 'loan_intent', 'loan_grade', 'loan_int_rate'],
}
LABELS = {
    'person_age': 'Usia (tahun)', 'person_income': 'Pendapatan tahunan (USD)',
    'person_home_ownership': 'Status tempat tinggal', 'person_emp_length': 'Lama bekerja (tahun)',
    'cb_person_default_on_file': 'Pernah gagal bayar (biro kredit)', 'cb_person_cred_hist_length': 'Lama riwayat kredit (tahun)',
    'loan_amnt': 'Jumlah pinjaman (USD)', 'loan_intent': 'Tujuan pinjaman', 'loan_grade': 'Grade pinjaman (A = terbaik)',
    'loan_int_rate': 'Suku bunga (%)',
}
STEPS = {'person_age': 1, 'person_income': 1000, 'person_emp_length': 1, 'cb_person_cred_hist_length': 1,
         'loan_amnt': 500, 'loan_int_rate': 0.5}

PRESETS = {
    'Contoh: risiko tinggi': dict(person_age=23, person_income=24000, person_home_ownership='RENT', person_emp_length=1,
                                  cb_person_default_on_file='Y', cb_person_cred_hist_length=2, loan_amnt=12000,
                                  loan_intent='PERSONAL', loan_grade='D', loan_int_rate=15.5),
    'Contoh: risiko rendah': dict(person_age=38, person_income=85000, person_home_ownership='MORTGAGE', person_emp_length=9,
                                  cb_person_default_on_file='N', cb_person_cred_hist_length=12, loan_amnt=8000,
                                  loan_intent='HOMEIMPROVEMENT', loan_grade='A', loan_int_rate=7.5),
}


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('Tentang model')
    st.write(meta['model'])
    m = meta['metrics_test']
    st.caption(f"Dievaluasi pada {meta['n_test']:,} pemohon test yang tidak dipakai saat pelatihan.")
    c1, c2 = st.columns(2)
    c1.metric('ROC-AUC', f"{m['roc_auc']:.3f}")
    c2.metric('KS', f"{m['ks']:.3f}")
    c1.metric('Gini', f"{m['gini']:.3f}")
    c2.metric('Brier', f"{m['brier']:.3f}")
    st.divider()
    st.subheader('Asumsi ekonomi')
    lgd = st.slider('Loss Given Default (LGD)', 0.2, 1.0, float(meta['policy']['lgd']), 0.05,
                    help='Bagian pokok pinjaman yang hilang bila peminjam gagal bayar.')
    horizon = st.slider('Lama bunga diperhitungkan (tahun)', 1.0, 5.0, float(meta['policy']['horizon']), 0.5)
    st.caption('Asumsi ilustratif. Dataset tidak memuat tenor maupun nilai pemulihan. '
               'Data: Credit Risk Dataset (Kaggle).')

# ----------------------------------------------------------------------------- header
st.title('🏦 Credit Risk Predictor')
st.write('Isi data pemohon pinjaman untuk melihat **estimasi probabilitas gagal bayar (PD)**, keputusan persetujuan '
         'berdasarkan ekspektasi laba, dan faktor yang paling memengaruhi estimasi tersebut.')

b1, b2, _ = st.columns([1, 1, 3])
for col, name in zip((b1, b2), PRESETS):
    col.button(name, on_click=apply_preset, args=(name,), use_container_width=True)

# ----------------------------------------------------------------------------- form
inputs = {}
cols = st.columns(len(GROUPS))
for col, (title, names) in zip(cols, GROUPS.items()):
    with col:
        st.subheader(title)
        for name in names:
            spec, label = schema[name], LABELS[name]
            if spec['type'] == 'cat':
                opts = spec['options']
                inputs[name] = st.selectbox(label, opts, index=opts.index(spec['default']), key=name)
            else:
                step = STEPS[name]
                inputs[name] = st.number_input(label, min_value=spec['min'], max_value=spec['max'] * 1.5,
                                               value=float(spec['default']), step=float(step), key=name)

# ----------------------------------------------------------------------------- prediksi
st.divider()
if st.button('Hitung risiko', type='primary'):
    row = add_features(pd.DataFrame([inputs]))
    prep, clf = model.named_steps['prep'], model.named_steps['model']
    pd_hat = float(model.predict_proba(row)[0, 1])

    amount, rate = inputs['loan_amnt'], inputs['loan_int_rate'] / 100
    breakeven = rate * horizon / (rate * horizon + lgd)
    exp_profit = (1 - pd_hat) * rate * horizon * amount - pd_hat * lgd * amount

    left, right = st.columns([1, 2])
    with left:
        st.metric('Probabilitas gagal bayar (PD)', f'{pd_hat:.1%}')
        st.progress(min(max(pd_hat, 0.0), 1.0))
        st.metric('PD titik impas pinjaman ini', f'{breakeven:.1%}',
                  help='PD maksimum agar ekspektasi laba pinjaman ini tidak negatif.')
        st.metric('Ekspektasi laba', f'{exp_profit:,.0f} USD')
        if pd_hat < breakeven:
            st.success('**Disetujui.** PD di bawah titik impas, ekspektasi laba positif.')
        else:
            st.error('**Ditolak.** PD melebihi titik impas, ekspektasi laba negatif.')

    with right:
        st.subheader('Faktor yang paling memengaruhi estimasi')
        encoded = prep.transform(row)
        names = prep.get_feature_names_out()
        cat_cols = list(prep.transformers_[1][2])
        contribs = clf.get_booster().predict(xgb.DMatrix(encoded), pred_contribs=True)[0][:-1]
        labels = instance_labels(names, cat_cols, row.iloc[0], encoded[0])
        top = (pd.Series(contribs, index=labels)
               .sort_values(key=np.abs, ascending=False).head(8).sort_values())
        st.bar_chart(top.rename('Pengaruh terhadap PD (log-odds)'), horizontal=True)
        st.caption('Batang ke kanan (positif) menaikkan risiko gagal bayar, ke kiri menurunkannya. '
                   '`=` berarti kategori berlaku, `≠` berarti tidak berlaku. Dihitung langsung dari model '
                   '(kontribusi SHAP bawaan XGBoost).')
else:
    st.info('Atur data pemohon di atas, lalu klik **Hitung risiko**.')
