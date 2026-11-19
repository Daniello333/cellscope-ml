"""Streamlit UI: run with `cellscope-studio` after pip install -e '.[app]'."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from cellscope_ml.core import make_synthetic_demo
from cellscope_ml.studio import (
    fit_portable, model_from_json, model_to_json, predict_portable,
    read_uploaded, report_predictions, results_zip,
)

st.set_page_config(page_title='CellScope ML Studio', page_icon='🧬', layout='wide')
st.title('🧬 CellScope ML Studio')
st.caption('v1.0 · Single-cell RNA-seq · Explainable ML · Research only')
st.info('Narzędzie badawcze do klasyfikacji **znanych** populacji komórek. Flaga „uncertain” nie oznacza potwierdzonego nieznanego typu. Nie stosować do diagnostyki.')

with st.sidebar:
    st.header('Standard danych')
    st.markdown('**CSV:** wiersz = komórka; kolumny = geny + opcjonalnie `cell_id`, `cell_type`, `donor`.')
    st.markdown('**H5AD:** ekspresja w `.X`, nazwy genów w `.var_names`, etykiety/dawcy w `.obs`.')
    st.markdown('Tryb *przetworzony*: oczekujemy `log1p(10 000 × count / total UMI)`, bez standaryzacji z ujemnymi wartościami.')
    st.warning('Przesyłaj tylko pliki z prawem do przetwarzania. Pracujesz z lokalnym serwerem Streamlit; nie wystawiaj go publicznie.')

train_tab, annotate_tab, notes_tab = st.tabs(['1 · Trening modelu', '2 · Klasyfikacja komórek', 'Instrukcja i ograniczenia'])

with train_tab:
    st.subheader('Przygotuj klasyfikator')
    source = st.radio('Źródło danych treningowych', ['Przykład syntetyczny', 'Własny CSV / H5AD'], horizontal=True)
    train_file = st.file_uploader('Wybierz oznaczone dane', type=['csv','h5ad'], key='train_upload') if source.startswith('Własny') else None
    c1, c2, c3 = st.columns(3)
    with c1:
        label_col = st.text_input('Kolumna typu komórki', value='cell_type')
    with c2:
        group_col = st.text_input('Kolumna dawcy / próbki', value='donor', help='Zostaw puste tylko wtedy, gdy nie ma identyfikatorów biologicznie niezależnych próbek.')
    with c3:
        n_genes = st.number_input('Liczba genów w modelu', min_value=2, max_value=5000, value=30, step=1)
    train_mode = st.selectbox('Format ekspresji w danych treningowych', ['Przetworzone: log1p(CP10K)', 'Surowe zliczenia'], index=0)
    train_full = st.checkbox('CSV z surowymi danymi zawiera WSZYSTKIE geny (nie tylko panel)', value=False, key='train_full') if train_mode.startswith('Surowe') else False
    if source == 'Przykład syntetyczny':
        st.caption('Demo obejmuje 720 sztucznych komórek i trzy łatwe klasy; nie jest wynikiem biologicznym.')
    if st.button('Wytrenuj i przetestuj', type='primary', key='train_btn'):
        try:
            if source == 'Przykład syntetyczny':
                path = Path(__file__).resolve().parent / 'data' / 'demo_train.csv'
                blob, name = path.read_bytes(), path.name
            else:
                if train_file is None:
                    raise ValueError('Najpierw załaduj oznaczony plik treningowy.')
                blob, name = train_file.getvalue(), train_file.name
            mode = 'counts' if train_mode.startswith('Surowe') else 'processed'
            data = read_uploaded(blob, name, mode=mode, full_transcriptome=train_full)
            with st.spinner('Trening i walidacja…'):
                model, report, holdout = fit_portable(data, label=label_col.strip(), group=group_col.strip() or None,
                                                       n_genes=int(n_genes))
            st.session_state['cellscope_model'] = model
            st.session_state['cellscope_train_report'] = report
            st.session_state['cellscope_holdout'] = holdout
            st.success('Gotowe. Model jest dostępny w zakładce klasyfikacji.')
        except Exception as exc:
            st.error(f'Nie udało się wytrenować modelu: {exc}')
    if 'cellscope_train_report' in st.session_state:
        r = st.session_state['cellscope_train_report']
        m1, m2, m3 = st.columns(3)
        m1.metric('Holdout accuracy', f"{r['holdout_accuracy']:.1%}")
        m2.metric('Holdout macro F1', f"{r['holdout_macro_f1']:.3f}")
        m3.metric('Komórki testowe', str(r['n_holdout']))
        st.caption(f"Podział: {r['split_strategy']}; końcowy model wytrenowano ponownie na wszystkich {r['n_cells']} komórkach.")
        if r['split_strategy'] == 'stratified_cell_holdout':
            st.warning('Bez identyfikatorów dawców wynik może być zawyżony przez podobieństwo komórek jednej próbki.')
        st.dataframe(st.session_state['cellscope_holdout'].head(100), use_container_width=True)
        st.download_button('Pobierz model (bezpieczny JSON)',
                           data=model_to_json(st.session_state['cellscope_model']),
                           file_name='cellscope_model.cellscope.json', mime='application/json')
        with st.expander('Szczegóły walidacji'):
            st.json(r)

with annotate_tab:
    st.subheader('Przewiduj typy komórek')
    st.caption('Możesz użyć modelu z bieżącej sesji lub załadować model JSON zapisany wcześniej.')
    model_choice = st.radio('Wybierz źródło modelu',
        ['Model z bieżącej sesji', 'Model referencyjny Kang 2018 (4 typy)', 'Załaduj model JSON'],
        horizontal=True)
    saved_model = st.file_uploader('Model .cellscope.json', type=['json'], key='model_upload') if model_choice.startswith('Załaduj') else None
    if model_choice.startswith('Model referencyjny'):
        st.warning('Model Kang jest referencyjnym, niekalibrowanym klasyfikatorem 4 populacji PBMC; nie jest kliniczny ani uniwersalny.')
    pred_file = st.file_uploader('Dane do sklasyfikowania: CSV lub H5AD', type=['csv', 'h5ad'], key='predict_upload')
    p1, p2 = st.columns(2)
    with p1:
        pred_mode = st.selectbox('Format ekspresji nowych komórek', ['Przetworzone: log1p(CP10K)', 'Surowe zliczenia'], key='pred_mode')
    with p2:
        threshold = st.slider('Próg oznaczenia „accepted”', min_value=0.0, max_value=1.0, value=0.65, step=0.01)
    pred_full = st.checkbox('CSV raw counts obejmuje pełny transkryptom', value=False, key='predict_full') if pred_mode.startswith('Surowe') else False
    st.caption('Próg jest tylko regułą ostrożności; nie był kalibrowany do rozpoznawania nieznanych typów komórek.')
    if st.button('Klasyfikuj', type='primary', key='pred_btn'):
        try:
            if model_choice.startswith('Załaduj'):
                if saved_model is None:
                    raise ValueError('Wybierz plik JSON modelu.')
                model = model_from_json(saved_model.getvalue())
            elif model_choice.startswith('Model referencyjny'):
                ref_model_path = Path(__file__).resolve().parent / 'data' / 'kang2018_ctrl_reference.cellscope.json'
                model = model_from_json(ref_model_path.read_bytes())
            else:
                model = st.session_state.get('cellscope_model')
                if model is None:
                    raise ValueError('Najpierw wytrenuj model, wybierz model referencyjny albo prześlij bezpieczny plik JSON.')
            if pred_file is None:
                raise ValueError('Prześlij macierz komórek do sklasyfikowania.')
            mode = 'counts' if pred_mode.startswith('Surowe') else 'processed'
            data = read_uploaded(pred_file.getvalue(), pred_file.name, mode=mode,
                                 required_genes=model['selected_genes'], full_transcriptome=pred_full)
            pred = predict_portable(model, data, threshold=float(threshold))
            ref = data.metadata['cell_type'].astype(str).tolist() if 'cell_type' in data.metadata and data.metadata['cell_type'].notna().all() else None
            summary = report_predictions(pred, known_labels=model['classes'], reference=ref)
            st.session_state['cellscope_predictions'] = pred
            st.session_state['cellscope_summary'] = summary
            st.session_state['cellscope_prediction_model'] = model
            st.success('Zapisano predykcje i raport.')
        except Exception as exc:
            st.error(f'Nie można sklasyfikować komórek: {exc}')
    if 'cellscope_predictions' in st.session_state:
        summary = st.session_state['cellscope_summary']
        pred = st.session_state['cellscope_predictions']
        x1,x2,x3 = st.columns(3)
        x1.metric('Komórki', summary['n_cells'])
        x2.metric('Accepted', summary['n_accepted'])
        x3.metric('Uncertain', summary['n_uncertain'])
        if 'known_macro_f1' in summary:
            st.info(f"Znane klasy z etykiet referencyjnych: macro F1 = {summary['known_macro_f1']:.3f}; pominięte inne etykiety: {summary['unseen_reference_excluded']}.")
        st.bar_chart(pred.predicted_cell_type.value_counts())
        st.dataframe(pred.head(300), use_container_width=True)
        st.download_button('Pobierz predykcje CSV', pred.to_csv(index=False).encode('utf-8'),
                           file_name='cellscope_predictions.csv', mime='text/csv')
        st.download_button('Pobierz pełny raport ZIP',
                           data=results_zip(pred, summary, st.session_state['cellscope_prediction_model']),
                           file_name='cellscope_report.zip', mime='application/zip')

with notes_tab:
    st.markdown('''### Gotowość i zakres\n
- Program klasyfikuje tylko typy komórek obecne w danych treningowych (closed set).\n
- Warianty open-set (MSP, kNN, Mahalanobis) pozostają w starszym CLI jako **eksperymentalne**; nie są wdrożonym rozpoznawaniem nieznanych komórek.\n
- Dane treningowe i nowe próbki muszą korzystać z tej samej definicji ekspresji: `log1p(10 000 × gene_count / all_gene_UMI_total)`; dla danych surowych przetwarzamy sumy **wszystkich** genów.\n
- CSV powinien zawierać unikalne nazwy genów i identyfikatory `cell_id`. Przy klasyfikacji musi zawierać co najmniej geny wybrane przez model.\n
- Plik `.h5ad` może być analizowany jako surowe zliczenia albo już znormalizowana macierz `.X`. Jeżeli `.X` jest standaryzowana lub logarytmowana inną metodą, należy ją uprzednio przygotować.\n
- Wbudowany model referencyjny Kang 2018 obejmuje 4 klasy PBMC, 50 genów wybranych automatycznie i pochodzi z danych kontrolnych 8 dawców. Nie używaj go do rozpoznawania innych typów komórek.\n
- Eksport JSON nie zawiera kodu wykonywalnego i nie wymaga `joblib.load`. Zapewnia przenośność dla modelu regresji logistycznej.\n
- Oceny holdout są orientacyjne; do oceny generalizacji wymagane są niezależne próbki, a docelowo niezależne badania.\n
### Jak zacząć\n
1. Wybierz **Przykład syntetyczny** i wytrenuj model.\n
2. Pobierz model JSON lub od razu przejdź do zakładki **Klasyfikacja**.\n
3. Wgraj `examples/demo_query.csv` z katalogu projektu i wykonaj predykcje.\n
4. Zamiast przykładu użyj własnych danych o zgodnej normalizacji i genach.\n
**Narzędzie ma charakter badawczy i edukacyjny, nie kliniczny.**\n''')
