"""Write the 2012 training year of the 32 selected electricity clients.

Reads the checksum-verified UCI archive written by download_data.py and keeps
the columns and per-client means recorded in data/processing_manifest.json, so
the training series use the same normalization as the 2013 test blocks. The
forecasters of run_forecast_mpc.py are fitted on these rows only.
"""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/electricity.zip"
OUT = ROOT / "data/processed/electricity_train.npz"


def main():
    source = json.loads((ROOT / "data/source_manifest.json").read_text())["electricity"]
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != source["expected_sha256"]:
        raise RuntimeError("electricity archive checksum mismatch")
    meta = json.loads((ROOT / "data/processing_manifest.json").read_text())["electricity"]
    columns = meta["selected_columns"]
    means = np.asarray(meta["training_means_kw"], dtype=float)
    with zipfile.ZipFile(RAW) as z:
        member = next(n for n in z.namelist()
                      if n.endswith("LD2011_2014.txt") and not n.startswith("__MACOSX"))
        parts, stamps = [], []
        with z.open(member) as f:
            for chunk in pd.read_csv(f, sep=";", decimal=",", index_col=0,
                                     usecols=lambda c: c in columns or c.startswith("Unnamed"),
                                     chunksize=4096):
                sub = chunk.loc[(chunk.index >= "2012-01-01") & (chunk.index < "2013-01-01"), columns]
                if len(sub):
                    parts.append(sub.to_numpy(float) / means)
                    stamps.extend(sub.index)
    data = np.concatenate(parts)
    assert data.shape == (meta["train_rows"], 32) and np.isfinite(data).all()
    assert np.allclose(data.mean(axis=0), 1.0, atol=1e-9)
    np.savez_compressed(OUT, demand=data, timestamps=np.asarray(stamps), columns=np.asarray(columns))
    print("wrote", OUT, data.shape)


if __name__ == "__main__":
    main()
