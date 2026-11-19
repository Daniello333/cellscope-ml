# CellScope ML Security Notes

- The Studio loads only JSON numeric model parameters. It never deserializes uploaded `joblib`/pickle objects. The older research CLI has explicit joblib support; do not use it with untrusted artifacts.
- Uploaded `.h5ad` uses the HDF5 parsing stack (`anndata`, `h5py`). Use only trusted research data, and do not expose the Streamlit development server directly to the internet.
- The local app binds to `127.0.0.1` by default. There is no authentication, access control, or deployment hardening.
- Uploads are size-limited to 120 MB and input matrices are guarded before dense conversion, but an H5AD may temporarily consume more memory during file parsing. For large datasets, process offline in controlled chunks.
- Reference labels may encode batch/annotation bias. Use donor-disjoint splits whenever possible; do not trust cell-stratified accuracy for biological generalization.
- No clinical, treatment, medical-device or regulated decision making is supported.
