# Local setup: dataset and environment

## Download the graph-level dataset

Download the PowerGraph graph-level data (~2.7 GB uncompressed) from
[Figshare](https://figshare.com/ndownloader/files/46619158) and extract it into a top-level `dataset/` folder
(git-ignored), so that each grid has its raw MATLAB files at `dataset/<grid>/<grid>/raw/`:

```bash
wget -O data.tar.gz "https://figshare.com/ndownloader/files/46619158"
tar -xf data.tar.gz   # then move/rename so the layout below holds
```

```
dataset/
  ieee24/ieee24/raw/{Bf,blist,Ef,exp,of_bi,of_mc,of_reg,Ef_nc}.mat
  ieee39/ieee39/raw/...
  ieee118/ieee118/raw/...
  uk/uk/raw/...
```

Processed caches (`processed_b/`, `processed_r/`, `processed_m/`) are created next to `raw/` on first use.
If you have caches from before PR #13 (the contingency-detection fix), delete them; the corrected cache is `data_v2.pt`.

## Environment

Tested with Python 3.11 on macOS (CPU), matching `requirements.txt`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_environment.py
python -m unittest discover -s tests -v
```

## Reproduce a baseline run

```bash
python code/train_gnn.py --data_save_dir dataset --model_save_dir model \
  --dataset_name ieee24 --datatype regression --model_name gcn
```

`--datatype` is one of `binary`, `multiclass`, `regression`; `--model_name` one of `gcn`, `gat`, `gin`, `transformer`, `gps`.
Add `--sweep True` to run the full benchmark sweep instead of a single configuration.
