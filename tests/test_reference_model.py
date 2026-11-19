from pathlib import Path
import numpy as np
from cellscope_ml.studio import model_from_json, predict_portable, read_csv_bytes


def test_bundled_kang_reference_and_source_provenance():
    root = Path(__file__).resolve().parents[1]
    source = root/'src/cellscope_ml/data/kang2018_ctrl_reference.cellscope.json'
    model = model_from_json(source.read_bytes())
    assert len(model['selected_genes']) == 50
    assert model['classes'] == ['B cells', 'CD14+ Monocytes', 'CD4 T cells', 'NK cells']
    source_data = Path('/mnt/data/experiment_v091_input/kang_prepared_v05_ctrl.csv')
    if source_data.exists():
        ds = read_csv_bytes(source_data.read_bytes(), required_genes=model['selected_genes'])
        pred = predict_portable(model, ds)
        assert np.allclose(pred.filter(like='p::').sum(axis=1),1, atol=1e-12)
        assert len(pred) == 2400
