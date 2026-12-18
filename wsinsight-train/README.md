# wsinsight-train

End-to-end, **headless** CLI to train [WSInsight](https://github.com/huangch/wsinsight)
CellViT cell-classification heads from paired **10x Xenium + H&E** — no GUI, no
QuPath required. Distribution `wsinsight-train`; package + command `wsitrain`.

KurtoRank labels Xenium cells, those cells are placed on the H&E (Xenium
centroids by default, or a StarDist/Cellpose nucleus mask with
`--nuclei-source he-mask`), labels transfer by ST2WSI registration (SIFT affine
by default, optional bUnwarpJ B-spline), tiles train a CellViT head, and the
result is exported as a wsinsight-ready model folder.

---

## Install

```bash
bash conda-setup.sh wsitrain -r          # torch + cellpose + kurtorank + wsitrain
conda activate wsitrain
export CELLVIT_ROOT=/path/to/CellViT-plus-plus
```

Editable dev install: `pip install -e .` (kurtorank is editable from `../kurtorank`).

## Input data contract

Auto-discovered recursively under `--input`; a sample = any dir containing
`outs/cells.parquet` + a sibling H&E `*_he_*image.ome.tif`. Per-sample
registration files live in `outs/`:

```
<sample>/
  outs/
    cells.parquet
    analysis/clustering/gene_expression_graphclust/clusters.csv
    celltype_assignment_<task>_label.csv        # from kurtorank annotate
    registration_params.json                    # from ST2WSI (SIFT affine)
    direct_transf.txt                           # optional; only --transform affine+bspline
  *_he_image.ome.tif
```

A sample is "aligned" if registration files exist (or the H&E is already
pixel-aligned). `wsitrain check` lists what it found in
`<output>/wsitrain_samples.csv`; that file is a report, not an input.

## Commands

```bash
wsitrain check --input DIR [--tissue T] [--output DIR]  # preflight: samples + env + GPU
wsitrain run --input DIR --tissue T ...      # full pipeline
wsitrain <stage> --input DIR --tissue T ...  # one stage, e.g. wsitrain segment
wsitrain export-histoplus ...                # convert a HistoPLUS checkpoint
wsitrain export-cytoformer ...               # convert a CytoFormer checkpoint
wsitrain schema                              # JSON schema of every command
wsitrain --version
```

Training scope via `--tissue`: one (`breast`), subset (`breast,lung`), or all
(`pantissue`). Stages: `annotate → segment → transfer → tile | crop → split →
train → validate → export → report`, and each is also a command of its own.

`tile` and `crop` are alternatives, picked by `--object-detection`: `end2end`
(the default) cuts tiles for CellViT, `stardist` cuts one crop per cell for a
torchvision classifier that an external detector feeds at inference. The
stage that does not apply reports itself skipped.

Run the lot with `wsitrain run` (drop stages with `--run-skip a b`), or drive the
pipeline one command at a time. A stage command refuses to start unless the
stages it depends on are marked done in the manifest and their output is still
there, so `wsitrain tile` on a fresh `--output` tells you to run `transfer`
first rather than producing an empty tile set. Each stage command offers only
the flags its own stage reads; anything else it needs is carried over from the
config the previous command wrote into `--output`. Completed stages are skipped
on re-run (`--force` overrides, and also discards the masks segment would
otherwise reuse).

### Export HistoPLUS and CytoFormer checkpoints

These commands convert authorized local checkpoints into WSInsight-compatible
bundles. They are separate from the training pipeline's `wsitrain export`
stage. Run them in an environment with PyTorch and the corresponding upstream
source and dependencies available; neither upstream package is needed later
for WSInsight inference.

For HistoPLUS, use the matching 20x or 40x checkpoint and an upstream source
checkout on `PYTHONPATH`. HistoPLUS currently requires its pinned `timm` 1.0.8:

```bash
PYTHONPATH=/path/to/histoplus wsitrain export-histoplus \
  --weights /path/to/histoplus_cellvit_segmentor_40x.pt \
  --magnification 40x --output models/histoplus-40x
```

For CytoFormer, `--model-dir` contains `checkpoint.pth` and
`organ_celltype_map.json`. Export one organ at a time; the optional Cellpose
detector settings are embedded in the resulting bundle:

```bash
PYTHONPATH=/path/to/CytoFormer wsitrain export-cytoformer \
  --model-dir /path/to/cytoformer-checkpoints --organ colon \
  --detector cellpose --cellpose-model /models/cellpose/cpsam_v2 \
  --output models/cytoformer-colon-cellpose
```

Choose a new, non-existing output directory for each export. The commands do
not download checkpoints or redistribute weights. HistoPLUS and CytoFormer
have upstream license restrictions; obtain the checkpoints and use or share
the resulting bundles only as those licenses permit. Use separate export
environments if the upstream packages' dependency versions conflict.

### Use HistoPLUS nuclei for Xenium label transfer

Run the native HistoPLUS model in WSInsight on the same H&E images that the
training run reads, then point the segment stage at its `export-geojson/`
directory. Files may be named after the slide (as WSInsight writes them) or
`<sample_id>.geojson`.

```bash
wsinsight run --wsi-dir he/ --results-dir results-histoplus/ \
  --zoo-model-dir models/histoplus-40x --export-geojson
wsitrain run --input DIR --tissue T --nuclei-source he-mask \
  --segmenter histoplus --histoplus-geojson-dir results-histoplus/export-geojson
```

The segment stage rasterizes nuclear polygons on the original H&E pixel
grid and rejects contours outside it. Overlapping pixels belong to the last
polygon in the file. The transfer
stage still supplies labels from Xenium; it does not train on HistoPLUS's
predicted classes. This option does not train or fine-tune HistoPLUS weights.
If you replace prediction files in place, pass `--redo-segment` to rebuild
the masks and dependent stages.

### Training a non-end-to-end cell classifier

```bash
wsitrain run --input DIR --tissue breast \
  --object-detection stardist --architecture resnet50 \
  --patch-size-pixels 56 --patch-spacing-um-px 0.274 \
  --stain-normalization --epochs 50 --batch-size 128 --lr 1e-4
```

`--architecture` is any name `torchvision.models.get_model` accepts. The four
geometry settings have no defaults: they decide what the deployed model expects,
and a wrong guess trains a model that scores well here and misclassifies under
wsinsight. `--stain-normalization` Macenko-normalises each crop through the same
HistomicsTK call wsinsight uses at inference, estimating one matrix per slide
from `--norm-sample-size` cells.

`export` writes `object_detection: {name: stardist, ...}` into the model config,
which is what makes wsinsight detect cells first and hand this model only the
crops. The percentiles it records are the ones `segment` ran with, so detection
matches between training and inference.

To have wsinsight detect with Cellpose instead, pass `--object-detection
cellpose --segmenter cellpose`; `export` then records `--cellpose-model`,
`--diameter`, `--cellpose-flow-threshold` and `--cellpose-batch-size`. Pass a
local checkpoint path as `--cellpose-model` when the deployment host cannot
download Cellpose weights.

### Where a setting's value comes from

Four layers, lowest priority first:

```
defaults/run.yaml  <  <output>/run-<tissue>.yaml  <  --config FILE  <  CLI flags
```

Every command prints which layer each of its settings came from; `--show-config`
lists the ones sitting at their defaults too. Settings a command does not read
(`--val-frac` during `segment`, say) are still carried forward for the stages
that do, and reported as such.

`--config` **patches** the saved record rather than replacing it. The saved file
is a full dump, so replacing it would revert every earlier non-default choice
and invalidate the stages that produced them. The two flags are independent:

| | base layers | use for |
|---|---|---|
| `--config F` | defaults + saved + F | change a few settings on an existing run |
| `--reset-config` | defaults | start clean; what the scripts do |
| `--config F --reset-config` | defaults + F | reproduce a run exactly from its `run-<tissue>.yaml` |

A `--config` file is hand-written, so it is checked strictly: an unrecognised
setting is an error with a suggestion, and values are validated against the same
choices the flags accept. `input`, `tissue` and `output` in the file are ignored
— they always come from the command line, so a saved record can be fed back
verbatim.

Key flags: `--task` (label space: `sthelar_full|sthelar_coarse|sthelar_cancer_normal|
hne|pantissue|pannuke|lcp`, default `sthelar_full` — note the `scripts/` pass
`pantissue`), `--segmenter cellpose|stardist`,
`--transform affine+bspline|affine|none`, `--tune N` (auto-tune iters).

`--nuclei-source` decides where training cell positions come from:
`xenium-coords` (default) projects the Xenium centroid onto H&E and **skips
`segment` entirely**; `he-mask` runs the segmenter on H&E and looks up the mask
nucleus per cell. `--segmenter` only matters on the `he-mask` path.

`--gpus` is Docker-style: `all` (default) = every visible CUDA device, `0` or
`0,1` = an explicit subset, `cpu` = no GPU. Multi-GPU applies to the `segment`
fan-out; CellViT's cell-classifier is single-device, so **train uses the first
id** and says so. `--gpus cpu` cannot train — stop before `split` with
`--run-skip split train validate export report`.

`--tile-workers N` shards the (pure-CPU) tile stage across cores, one slide per
worker. `--samples ID …` restricts a run to named samples, for sharding work
across processes.

### Re-running a stage

Completed stages are skipped on re-run. To force one:

```bash
wsitrain run ... --redo-train        # wipe train's artefacts and re-run
wsitrain run ... --redo-split        # also re-renders the CellViT config
wsitrain run ... --force             # wipe everything (legacy)
```

A `--redo-<stage>` flag exists for every stage and **cascades**: naming one
invalidates every later stage, since their output derived from it. Changing a
setting the manifest tracks does the same automatically, so `--redo-*` is for
re-running without a settings change.

## Scripts

```bash
bash scripts/train_one_tissue_by_tile.sh breast [input_dir] [output_dir]
bash scripts/train_multiple_tissues_by_tile.sh breast,lung [input_dir] [output_dir]  # pooled subset
bash scripts/train_pantissue_by_tile.sh [input_dir] [output_dir]            # all tissues pooled
```

Each has a `_by_slide` counterpart that holds out whole slides instead of tiles.

Env overrides: `TASK`, `SEGMENTER`, `NUCLEI_SOURCE`, `TRANSFORM`,
`STARDIST_MODEL_DIR`, `VAL_FRAC`, `SEED`, `TUNE`, `RUN_SKIP`, `FORCE`, `REDO`,
`GPUS`, `TILE_WORKERS`, `ARCHITECTURE`, `STAIN_NORMALIZATION`,
`NORM_SAMPLE_SIZE`, `CELLPOSE_BATCH_SIZE`, `ENVBIN`, `CELLVIT_ROOT`.

The scripts default to `TASK=pantissue`, `NUCLEI_SOURCE=xenium-coords` and
`TRANSFORM=affine+bspline` — not wsitrain's own shipped defaults. On the
end2end path they force `--no-stain-normalization` (CellViT trains on raw H&E,
and Macenko raises on near-uniform crops) and say so if you set it.
They also export `COLUMNS` from the tty so progress bars and the CellViT
summary table follow the real terminal width even when output is redirected.

```bash
REDO=train TILE_WORKERS=8 bash scripts/train_one_tissue_by_tile.sh breast
```

Each script passes `--reset-config`, so its flags alone define the run.
Caches default to `/workspace/.cellpose` + `/workspace/.torch`; tmp to `/tmp`.

## Outputs (under `--output`)

```
models/<tissue>/main/   config.json + torchscript_model.pt + label_map.yaml  (wsinsight-ready)
report/<tissue>/        confusion_matrix.png, scores.json, summary.txt, tuning_log.jsonl
trainingset/<tissue>/   tiles, label_map.yaml, splits/, train_configs/
cells/<tissue>/         one HDF5 per slide (--object-detection stardist)
logs/<tissue>/          CellViT run dirs (checkpoints + val_results)
masks/, nuclei/         intermediates
run-<tissue>.yaml       resolved config, inherited by the next command
manifest-<tissue>.json  per-stage status
```

Each `cells/<tissue>/<sample>.h5` holds `images` (what the model trains on),
`images_raw` (the same crops before stain normalisation), `labels`, and the
source `x_px`/`y_px`. The Macenko matrices are stored as attributes, so a crop
can be traced back to how it was normalised. Reading a slide again costs about
5 ms per cell against 1 ms to re-normalise, which is why the raw pixels are
kept.

## Pan-cancer vs subset

`--tissue pantissue` pools every sample; `--tissue breast,lung` pools a chosen
subset (replaces the old per-tissue aggregate). All share one label_map.

## Notes

- Registration is **applied**, not generated — produce it with ST2WSI first.
- `--tune N` retrains, keeping changes that improve macro-F1 (one lever/iter).
- The `wsinsight` model folder loads directly like `zoo/.../CellViT-SAM-H-x40/main`.
