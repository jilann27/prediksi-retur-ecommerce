"""Aplikasi Streamlit - Prediksi Pengajuan Retur Pesanan E-Commerce (Capstone Bimbingan Karir Data Science)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import utils  # noqa: F401  (harus diimpor sebelum model dimuat: pipeline merujuk ke utils.clean_features)
from utils import FEATURES, CAT_COLS

BASE = Path(__file__).parent

st.set_page_config(page_title='Prediksi Retur Pesanan E-Commerce', page_icon='📦', layout='wide')


# ----------------------------------------------------------------------------- memuat model dan metadata
@st.cache_resource(show_spinner='Memuat model...')
def muat_model():
    return joblib.load(BASE / 'model_retur.joblib')


@st.cache_data
def muat_meta():
    return json.loads((BASE / 'metadata.json').read_text(encoding='utf-8'))


try:
    model = muat_model()
    meta = muat_meta()
except FileNotFoundError as e:
    st.error(f'File tidak ditemukan: {e.filename}. Pastikan model_retur.joblib, metadata.json, '
             'dan utils.py berada satu folder dengan app.py.')
    st.stop()

# ----------------------------------------------------------------------------- deskripsi fitur
# (label, deskripsi, tipe, peran)
FITUR_INFO = {
    'support_contact_count': ('Jumlah kontak ke layanan dukungan', 'Berapa kali pelanggan menghubungi layanan dukungan untuk pesanan ini.', 'Numerik', 'Faktor utama'),
    'order_amount_hike_pct': ('Kenaikan nilai pesanan (%)', 'Persentase kenaikan nilai pesanan. Nilai yang kosong atau di batas bawah (11%) berkaitan dengan retur yang lebih tinggi.', 'Numerik', 'Faktor utama'),
    'survey_satisfaction_score': ('Skor kepuasan survei (1-10)', 'Skor kepuasan pelanggan dari survei.', 'Numerik', 'Faktor utama'),
    'customer_rating': ('Rating pelanggan (1-5)', 'Rating pelanggan terhadap pesanan.', 'Numerik', 'Faktor utama'),
    'account_age_months': ('Usia akun (bulan)', 'Usia akun pelanggan. 0 berarti kurang dari 1 bulan, 21 berarti lebih dari 20 bulan.', 'Numerik', 'Pendukung'),
    'promised_delivery_days': ('Estimasi pengiriman yang dijanjikan (hari)', 'Lama pengiriman yang dijanjikan kepada pelanggan.', 'Numerik', 'Pendukung'),
    'warehouse_processing_hours': ('Pemrosesan di gudang (jam)', 'Lama pesanan diproses di gudang.', 'Numerik', 'Pendukung'),
    'delivery_attempts': ('Percobaan pengiriman', 'Jumlah percobaan pengiriman.', 'Numerik', 'Pendukung'),
    'locker_distance_km': ('Jarak ke loker (km)', 'Jarak pelanggan ke loker pengambilan paket.', 'Numerik', 'Pendukung'),
    'product_weight_kg': ('Berat produk (kg)', 'Berat produk yang dipesan.', 'Numerik', 'Pendukung'),
    'customer_segment': ('Segmen pelanggan', 'Segmen pelanggan.', 'Kategori', 'Pendukung'),
    'order_priority': ('Prioritas pesanan', 'Tingkat prioritas pesanan.', 'Kategori', 'Pendukung'),
    'delivery_status': ('Status pengiriman', 'Status pengiriman pesanan.', 'Kategori', 'Pendukung'),
    'package_size': ('Ukuran paket', 'Ukuran paket pesanan.', 'Kategori', 'Pendukung'),
    'product_category': ('Kategori produk', 'Kategori produk yang dipesan.', 'Kategori', 'Pendukung'),
    'order_value_band': ('Rentang nilai pesanan', 'Rentang nilai pesanan.', 'Kategori', 'Pendukung'),
    'payment_method': ('Metode pembayaran', 'Metode pembayaran pesanan.', 'Kategori', 'Pendukung'),
    'shipping_method': ('Metode pengiriman', 'Metode pengiriman pesanan.', 'Kategori', 'Pendukung'),
    'preferred_contact_channel': ('Saluran kontak pilihan', 'Saluran komunikasi yang dipilih pelanggan.', 'Kategori', 'Pendukung'),
}

# batas input untuk fitur numerik: (min, max, langkah). Langkah bertipe int -> input bilangan bulat.
BATAS = {
    'support_contact_count': (0, 10, 1),
    'survey_satisfaction_score': (1.0, 10.0, 0.1),
    'order_amount_hike_pct': (11.0, 30.0, 0.1),
    'customer_rating': (1, 5, 1),
    'account_age_months': (0, 21, 1),
    'promised_delivery_days': (0, 15, 1),
    'warehouse_processing_hours': (1.0, 48.0, 0.1),
    'delivery_attempts': (1, 3, 1),
    'locker_distance_km': (0.3, 35.0, 0.1),
    'product_weight_kg': (0.1, 300.0, 0.1),
}
BOLEH_KOSONG = ['order_amount_hike_pct', 'survey_satisfaction_score', 'customer_rating', 'locker_distance_km']


def bawaan(nama):
    lo, hi, step = BATAS[nama]
    nilai = min(max(meta['fitur_num'][nama]['median'], lo), hi)
    return int(round(nilai)) if isinstance(step, int) else round(float(nilai), 1)


def input_numerik(nama, container, widget='number'):
    lo, hi, step = BATAS[nama]
    label = FITUR_INFO[nama][0]
    with container:
        if widget == 'slider':
            nilai = st.slider(label, lo, hi, bawaan(nama), step, help=FITUR_INFO[nama][1])
        else:
            nilai = st.number_input(label, lo, hi, bawaan(nama), step, help=FITUR_INFO[nama][1])
        kosong = st.checkbox('Tidak diketahui', key=f'kosong_{nama}') if nama in BOLEH_KOSONG else False
    return np.nan if kosong else nilai


def catatan_eda(r):
    """Catatan berbasis temuan EDA (bukan penjelasan internal model)."""
    c = []
    n = r['support_contact_count']
    if n >= 2:
        rasio = meta['rasio_retur_kontak'].get(str(int(min(n, 6))))
        if rasio is not None:
            c.append(f"Kontak ke layanan dukungan {int(n)} kali: pada data latih, {rasio:.0f}% pesanan "
                     f"dengan {'6 kontak atau lebih' if n >= 6 else 'jumlah kontak ini'} diretur (rata-rata keseluruhan sekitar 25%).")
    if pd.isna(r['order_amount_hike_pct']):
        c.append('Kenaikan nilai pesanan tidak diketahui: pada EDA, pesanan dengan nilai kosong diretur 42,6% (24,0% jika terisi).')
    elif r['order_amount_hike_pct'] <= 11.0:
        c.append('Kenaikan nilai pesanan berada di batas bawah (11,0%): pada EDA, 58,5% pesanan seperti ini diretur.')
    if not pd.isna(r['survey_satisfaction_score']) and r['survey_satisfaction_score'] <= 4:
        c.append('Skor survei rendah (4 atau kurang): skor rendah lebih sering muncul pada pesanan yang diretur (EDA).')
    if not pd.isna(r['customer_rating']) and r['customer_rating'] <= 3:
        c.append('Rating 3 atau kurang: pada EDA, retur sekitar 30-37%, dibanding sekitar 15-16% pada rating 4-5.')
    if r['account_age_months'] == 0:
        c.append('Akun baru (kurang dari 1 bulan): pada EDA, 41,1% pesanan diretur.')
    return c


# ----------------------------------------------------------------------------- sidebar
m = meta['metrik_uji']
with st.sidebar:
    st.header('Tentang model')
    st.write(f"**{meta['model']['nama']}** hasil hyperparameter tuning, dilatih pada {meta['model']['n_latih']:,} pesanan.")
    st.caption('Performa pada data uji (belum pernah dilihat model):')
    c1, c2 = st.columns(2)
    c1.metric('F1-score', f"{m['F1-score']:.3f}")
    c2.metric('Recall', f"{m['Recall']:.3f}")
    c1.metric('Precision', f"{m['Precision']:.3f}")
    c2.metric('Accuracy', f"{m['Accuracy']:.3f}")
    st.divider()
    st.subheader('Asumsi dan batasan')
    st.markdown(
        '- Model dipakai **setelah pesanan dikirim/diterima**, karena memakai umpan balik pelanggan '
        '(kontak dukungan, skor survei, rating).\n'
        '- Skor yang ditampilkan adalah **skor risiko model**, belum dikalibrasi sebagai probabilitas sebenarnya.\n'
        '- Fitur penting menunjukkan apa yang dipakai model, **bukan sebab-akibat**.\n'
        '- F1 sekitar 0,71 diukur pada data uji yang bebas kebocoran. Skor 0,9+ pada skenario Direct berasal dari '
        'kebocoran data (`return_reason`) dan baris duplikat, sehingga tidak mencerminkan performa nyata.')

# ----------------------------------------------------------------------------- halaman utama
st.title('📦 Prediksi Pengajuan Retur Pesanan E-Commerce')
st.write('Isi data pesanan, lalu model akan memperkirakan apakah pesanan tersebut **berpotensi diajukan retur** '
         'sehingga tim dapat menanganinya lebih awal.')

tab_prediksi, tab_fitur, tab_performa = st.tabs(['Prediksi', 'Penjelasan fitur', 'Performa dan faktor utama'])

# ----------------------------------------------------------------------------- tab 1: prediksi
with tab_prediksi:
    with st.form('form_prediksi'):
        st.subheader('Faktor utama')
        kiri, kanan = st.columns(2)
        data = {}
        data['support_contact_count'] = input_numerik('support_contact_count', kiri, 'slider')
        data['survey_satisfaction_score'] = input_numerik('survey_satisfaction_score', kiri)
        data['order_amount_hike_pct'] = input_numerik('order_amount_hike_pct', kanan)
        data['customer_rating'] = input_numerik('customer_rating', kanan, 'slider')

        with st.expander('Detail pelanggan, pesanan, dan pengiriman (nilai bawaan = nilai paling umum)', expanded=False):
            a, b, c = st.columns(3)
            for nama, kol in [('account_age_months', a), ('promised_delivery_days', b), ('warehouse_processing_hours', c),
                              ('delivery_attempts', a), ('locker_distance_km', b), ('product_weight_kg', c)]:
                data[nama] = input_numerik(nama, kol)
            for i, nama in enumerate(CAT_COLS):
                opsi = sorted(meta['fitur_cat'][nama])
                modus = opsi.index(meta['fitur_cat'][nama][0])
                with [a, b, c][i % 3]:
                    data[nama] = st.selectbox(FITUR_INFO[nama][0], opsi, index=modus,
                                              format_func=str.title, help=FITUR_INFO[nama][1])
        kirim = st.form_submit_button('Prediksi', type='primary', width='stretch')

    if kirim:
        baris = pd.DataFrame([data])[FEATURES]
        label = int(model.predict(baris)[0])
        skor = float(model.predict_proba(baris)[0, 1])

        st.divider()
        st.subheader('Hasil prediksi')
        kol_a, kol_b = st.columns([1, 2])
        kol_a.metric('Skor risiko retur', f'{skor * 100:.1f}%')
        kol_a.progress(min(max(skor, 0.0), 1.0))
        kol_a.caption('Probabilitas dari model, belum dikalibrasi. Batas keputusan model: 50%.')
        with kol_b:
            if label == 1:
                st.error('**Diprediksi: DIAJUKAN RETUR.** Prioritaskan tindak lanjut proaktif, misalnya menghubungi '
                         'pelanggan atau memeriksa kondisi barang dan pengirimannya.')
            else:
                st.success('**Diprediksi: TIDAK diajukan retur.** Pesanan dapat dipantau seperti biasa.')
            catatan = catatan_eda(baris.iloc[0])
            st.markdown('**Catatan dari EDA untuk input ini** (konteks, bukan penjelasan internal model):')
            if catatan:
                for t in catatan:
                    st.markdown(f'- {t}')
            else:
                st.markdown('- Tidak ada faktor risiko yang menonjol pada input ini menurut temuan EDA.')
        with st.expander('Lihat data yang dikirim ke model'):
            st.dataframe(baris.T.rename(columns={0: 'nilai'}).astype(str), width='stretch')

# ----------------------------------------------------------------------------- tab 2: penjelasan fitur
with tab_fitur:
    st.subheader('Fitur yang dipakai model')
    st.write('Model memakai 19 fitur. Kolom `order_id`, `return_reason`, `customer_city`, `order_date`, '
             '`estimated_monthly_spend_usd`, `origin_zone_code`, dan `product_certification` tidak dipakai '
             '(kebocoran data, tidak informatif, atau redundan).')
    perm = {d['fitur']: d['permutation'] for d in meta['importance']}
    tabel = pd.DataFrame([{'Fitur': k, 'Nama': v[0], 'Deskripsi': v[1], 'Tipe': v[2], 'Peran': v[3],
                           'Importance (penurunan F1)': perm.get(k)} for k, v in FITUR_INFO.items()])
    st.dataframe(tabel.sort_values('Importance (penurunan F1)', ascending=False), hide_index=True, width='stretch')
    st.caption('Importance = penurunan F1 pada data uji ketika nilai fitur diacak (permutation importance). '
               'Nilai sekitar nol atau negatif berarti fitur hampir tidak berkontribusi.')

# ----------------------------------------------------------------------------- tab 3: performa dan faktor utama
with tab_performa:
    st.subheader('Faktor yang paling memengaruhi retur')
    imp = pd.DataFrame(meta['importance']).set_index('fitur')
    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown('**Permutation importance (10 teratas)**')
        st.bar_chart(imp['permutation'].sort_values(ascending=False).head(10), horizontal=True)
    with kanan:
        st.markdown('**Persentase retur menurut jumlah kontak ke layanan dukungan**')
        rk = pd.Series(meta['rasio_retur_kontak'])
        rk.index = [('6+' if k == '6' else k) for k in rk.index]
        st.bar_chart(rk, x_label='Jumlah kontak', y_label='% retur')
    st.markdown(
        'Retur terutama berkaitan dengan **pengalaman pelanggan setelah pesanan diterima**: makin sering menghubungi '
        'layanan dukungan, makin rendah skor kepuasan dan rating, serta kenaikan nilai pesanan yang kecil atau tidak '
        'tercatat, makin besar kemungkinan retur. Atribut statis seperti kemasan atau metode pembayaran hampir tidak berpengaruh.')

    st.divider()
    st.subheader('Performa model terpilih pada data uji')
    cm = meta['confusion_matrix']
    kiri, kanan = st.columns([1, 2])
    with kiri:
        st.markdown('**Confusion matrix**')
        st.dataframe(pd.DataFrame([[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]],
                                  index=['Aktual: tidak retur', 'Aktual: retur'],
                                  columns=['Prediksi: tidak retur', 'Prediksi: retur']), width='stretch')
        st.caption(f"{cm['fn']} retur terlewat, {cm['fp']} pesanan salah ditandai retur.")
    with kanan:
        st.markdown('**Perbandingan 9 model**')
        banding = pd.DataFrame(meta['perbandingan'])
        st.dataframe(banding.style.format({c: '{:.4f}' for c in ['Accuracy', 'Precision', 'Recall', 'F1-score']}),
             hide_index=True, width='stretch')
        st.caption('Skenario Direct memuat kebocoran data (return_reason) dan duplikat, sehingga skornya tinggi tetapi '
                   'tidak mencerminkan performa pada pesanan baru. Pemilihan model memakai skenario Preprocessing dan Tuning.')
    pv = banding.pivot(index='Model', columns='Skenario', values='F1-score')[['Direct', 'Preprocessing', 'Tuning']]
    st.markdown('**F1-score per skenario**')
    st.bar_chart(pv, stack=False)
