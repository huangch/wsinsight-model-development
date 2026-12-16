"""Run configuration: shipped defaults + CLI flags.

A run is fully described by a ``RunConfig``. The shipped ``defaults/run.yaml``
holds every tunable; every one of them is also reachable as a CLI flag, so a
run is reproducible from its command line alone.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import yaml

DEFAULTS_PATH = Path(__file__).resolve().parent / "defaults" / "run.yaml"

# Always supplied on the command line, never taken from a file.
_IO_FIELDS = ("input", "tissue", "output")

# Shared with argparse so the flag path and the YAML path agree on what is legal.
CHOICES: dict[str, tuple[str, ...]] = {
    "segmenter": ("cellpose", "stardist", "histoplus"),
    "transform": ("affine", "affine+bspline", "none"),
    "nuclei_source": ("xenium-coords", "he-mask"),
    "object_detection": ("end2end", "stardist", "cellpose"),
}


@dataclass
class RunConfig:
    # I/O
    input: Path
    tissue: str
    output: Path

    # segmentation
    segmenter: str = "stardist"
    histoplus_geojson_dir: Path | None = None
    cellpose_model: str = "cpsam"
    stardist_model: str = "2D_versatile_he"
    stardist_model_dir: Path | None = None   # parent of the csbdeep model folder
    stardist_cpu: bool = False               # TF-only; needed without a CUDA toolkit
    diameter: float | None = None
    cellpose_batch_size: int = 8         # tile batch; lower if GPU OOMs
    cellpose_flow_threshold: float = 0.0 # 0 = skip GPU flow QC (avoids WSI OOM)

    # registration transform
    # bUnwarpJ's elastic field is fitted on 4x-downsampled images with 8 intervals;
    # measured against Cellpose nuclei it costs 10-19 points of hit rate versus the
    # SIFT affine alone on every slide tested, so affine is the default.
    transform: str = "affine"            # affine | affine+bspline | none
    match_radius_px: int = 4             # search window for the nucleus lookup
    min_match_rate: float = 0.20         # drop slides whose registration is unusable
    # 'background' / 'filtered' are cells whose type is unknown, not junk: they turn
    # up at inference too, so keeping them gives the model somewhere to put them.
    drop_labels: tuple[str, ...] = ()

    # tiling (must match the historical export contract)
    tile_px: int = 1024
    mpp: float = 0.25
    min_cells: int = 5
    bg_thresh: float = 240.0
    overlap: float = 0.0
    # Number of OS processes to use for the tile stage. Each worker handles
    # one slide end-to-end; 1 keeps the original serial behaviour, >1 spreads
    # slides across cores. The segment stage is not affected.
    tile_workers: int = 1

    # Where training cell positions come from.
    #   xenium-coords (default): the Xenium cell centroid, projected through
    #     the SIFT/bUnwarpJ registration into H&E pixel coordinates, IS the
    #     training point. No segment stage is required. min_match_rate and
    #     match_radius_px carry no meaning in this mode.
    #   he-mask: the segment stage produces an H&E instance mask; transfer
    #     looks up the mask nucleus under each projected Xenium cell and
    #     drops cells that fail to land on a nucleus. match_radius_px is the
    #     search window around the projected point.
    nuclei_source: str = "xenium-coords"   # xenium-coords | he-mask

    # splits / weights
    val_frac: float = 0.20
    by_slide: bool = False               # tile-based (stratified per slide) split
    seed: int = 42
    weight_cap: float = 10.0

    # training
    backbone: str = "SAM-H-x40"
    fold: str = "fold_0"
    # pantissue matches the train_*.sh wrappers and every shipped head; a bare
    # `wsitrain run` without --task would otherwise land on the sptxinsight
    # vocabulary sthelar_full.
    task: str = "pantissue"
    gpus: str = "auto"
    tune: int = 0                        # 0 = single run; N = auto-tune iterations

    # markers
    markers_csv: Path | None = None
    top_k_markers: int = 25

    # non-end-to-end cell classifier. `object_detection` is the switch: with
    # "end2end" the CellViT path runs, otherwise cells come from that detector
    # and only the crop classifier is trained. The three None fields decide the
    # deployed model's geometry, so they are required rather than defaulted.
    object_detection: str = "end2end"    # end2end | stardist | cellpose
    architecture: str | None = None      # any torchvision classifier, e.g. resnet50
    patch_size_pixels: int | None = None
    patch_spacing_um_px: float | None = None
    stain_normalization: bool | None = None
    # csbdeep's normalize() defaults, made explicit: the exported model tells
    # wsinsight to detect with the same percentiles this run segmented with.
    stardist_normalization_pmin: float = 3.0
    stardist_normalization_pmax: float = 99.8
    norm_sample_size: int = 256          # cells used to estimate the stain matrix
    epochs: int = 100
    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    pretrained: bool = False
    num_workers: int = 8

    def __post_init__(self) -> None:
        # YAML gives a list, the CLI gives a tuple; pin one so the manifest
        # comparison and the declared type agree whatever the source.
        if not isinstance(self.drop_labels, tuple):
            self.drop_labels = tuple(self.drop_labels or ())
        # to_dict() stringifies Paths, so a config reloaded from disk would
        # otherwise hand stages a str where they expect a Path.
        for name in ("stardist_model_dir", "histoplus_geojson_dir", "markers_csv"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                setattr(self, name, Path(value))
        if self.segmenter == "histoplus":
            if self.histoplus_geojson_dir is None:
                raise ValueError("--segmenter histoplus requires --histoplus-geojson-dir")
            if self.nuclei_source != "he-mask":
                raise ValueError("--segmenter histoplus requires --nuclei-source he-mask")
        if self.object_detection != "end2end":
            missing = [n for n in ("architecture", "patch_size_pixels",
                                   "patch_spacing_um_px", "stain_normalization")
                       if getattr(self, n) is None]
            if missing:
                raise ValueError(
                    f"--object-detection {self.object_detection} needs "
                    + ", ".join("--" + m.replace("_", "-") for m in missing)
                    + ": they define the deployed model's geometry and have no "
                      "sensible default.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
            elif isinstance(v, tuple):
                # The manifest round-trips through JSON, which turns tuples into
                # lists; without this every reload looks like a config change.
                d[k] = list(v)
        return d


def load_defaults() -> dict[str, Any]:
    return yaml.safe_load(DEFAULTS_PATH.read_text()) or {}


def default_output(input_dir: Path, output: Path | None) -> Path:
    # Resolved, because `input` is stringified into the manifest and compared
    # verbatim: ./data and /abs/data would otherwise invalidate every stage.
    base = Path(output) if output else Path(input_dir) / "wsinsight_train_out"
    return base.expanduser().resolve()


def load_resolved(input_dir: Path, tissue: str, output: Path | None) -> dict[str, Any]:
    """Config left behind by an earlier command in the same --output, if any."""
    from .paths import resolved_config_path

    path = resolved_config_path(default_output(input_dir, output), tissue)
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def load_config_file(path: Path) -> dict[str, Any]:
    """Read a --config file. Unlike the saved record, this one is hand-written,
    so a typo is an error rather than something to tolerate."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise SystemExit(f"--config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise SystemExit(f"--config {path} is not valid YAML: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise SystemExit(f"--config {path} must be a mapping of setting: value")
    _reject_unknown_keys(loaded, path)
    _reject_bad_values(loaded, path)
    return loaded


def _reject_unknown_keys(values: dict[str, Any], path: Path) -> None:
    known = set(RunConfig.__dataclass_fields__)
    unknown = [k for k in values if k not in known]
    if not unknown:
        return
    lines = [f"--config {path} has settings wsitrain does not recognise:"]
    for key in sorted(unknown):
        near = difflib.get_close_matches(key, sorted(known - set(_IO_FIELDS)), n=1)
        lines.append(f"  {key}" + (f"    did you mean {near[0]}?" if near else ""))
    lines.append("run `wsitrain run --help` for the full list of settings.")
    raise SystemExit("\n".join(lines))


def _reject_bad_values(values: dict[str, Any], path: Path) -> None:
    # The flag path gets this from argparse `choices=`; a YAML path would
    # otherwise reach the stage that consumes it and fail hours later.
    for key, allowed in CHOICES.items():
        if key in values and values[key] not in allowed:
            raise SystemExit(
                f"--config {path}: {key}={values[key]!r} is not one of "
                f"{', '.join(allowed)}")


def resolve_config(input_dir: Path, tissue: str, output: Path | None, *,
                   overrides: dict[str, Any] | None = None,
                   base: dict[str, Any] | None = None,
                   config: dict[str, Any] | None = None,
                   ) -> tuple[RunConfig, dict[str, str]]:
    """Merge the config layers, and report where each field's value came from.

    Lowest priority first: shipped defaults < saved run-<tissue>.yaml <
    --config file < CLI flags. ``config`` patches the saved layer rather than
    replacing it: the saved record is a full dump, so replacing it would revert
    every earlier non-default choice and invalidate the stages that produced
    them.
    """
    merged = load_defaults()
    source = dict.fromkeys(merged, "default")
    known = RunConfig.__dataclass_fields__.keys()

    for values, label in ((base, "saved"), (config, "config"), (overrides, "flag")):
        for key, value in (values or {}).items():
            # input/tissue/output always come from the command line, so a saved
            # record or a config file may carry them but never set them.
            if value is None or key in _IO_FIELDS:
                continue
            if key not in known:
                continue      # only --config is strict; see load_config_file
            merged[key] = value
            source[key] = label

    merged = {k: v for k, v in merged.items() if k in known}
    return (RunConfig(input=Path(input_dir).expanduser().resolve(), tissue=tissue,
                      output=default_output(input_dir, output), **merged),
            {k: source[k] for k in merged})


def build_config(input_dir: Path, tissue: str, output: Path | None,
                 overrides: dict[str, Any] | None = None,
                 base: dict[str, Any] | None = None,
                 config: dict[str, Any] | None = None) -> RunConfig:
    """``resolve_config`` without the provenance, for callers that don't need it."""
    return resolve_config(input_dir, tissue, output, overrides=overrides,
                          base=base, config=config)[0]


# Settings the end2end (CellViT) path cannot honour, and why. CellViT builds its
# own DataLoaders and always starts from its checkpoint, so these never reach it.
_END2END_IGNORED = {
    "batch_size": "CellViT hardcodes its DataLoader batch_size to 8",
    "num_workers": "CellViT hardcodes its DataLoader num_workers to 8",
    "pretrained": "CellViT always starts from its own --cellvit-path checkpoint",
}


def check_effective(cfg: RunConfig, source: dict[str, str]) -> None:
    """Refuse a run whose settings the chosen path would silently drop.

    A value only counts as asked-for when it both came from a flag/config file
    and differs from the shipped default: saved dumps and full --config records
    restate every default, and re-raising on those would block every resume.
    """
    if getattr(cfg, "object_detection", "end2end") != "end2end":
        return                       # the cellcls path honours all of these
    shipped = load_defaults()
    bad = [(f, why) for f, why in _END2END_IGNORED.items()
           if source.get(f) in ("flag", "config")
           and getattr(cfg, f) != shipped.get(f)]
    if not bad:
        return
    lines = [f"  --{f.replace('_', '-')} = {getattr(cfg, f)!r}: {why}"
             for f, why in bad]
    raise SystemExit(
        "these settings cannot take effect on the end2end (CellViT) path:\n"
        + "\n".join(lines)
        + "\n\nDrop them, or train the cell classifier instead with "
          "--object-detection stardist --architecture <torchvision-model>, "
          "which does honour them.")
