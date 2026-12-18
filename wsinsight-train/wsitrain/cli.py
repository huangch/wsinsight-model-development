"""wsitrain CLI: checks, model exporters, and pipeline stage commands.

Every stage command is a thin alias for `run` restricted to that stage, so all
of them share one config/manifest/sample-discovery path through `dag.run`.
Each command offers only the flags its stage actually reads; anything the stage
needs but you did not type is carried over from the resolved config an earlier
command left in --output.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import __version__, STAGES
from .config import (CHOICES, RunConfig, check_effective, load_config_file,
                     load_resolved, resolve_config)
from .dataset import discover_samples, validate_input
from .paths import resolved_config_path


def _cmd_check(args) -> int:
    problems = validate_input(Path(args.input), args.tissue)
    samples = discover_samples(Path(args.input), args.tissue)
    print(f"input: {args.input}  tissue: {args.tissue}")
    print(f"samples: {len(samples)}")
    for s in samples:
        print(f"  - {s.sample_id} [{s.tissue}] aligned={s.aligned}")
    if samples:
        from .config import default_output
        from .dataset import write_manifest
        # Not --input: that is often a read-only mount, and this file is a
        # report about the run, not part of the dataset.
        mpath = default_output(Path(args.input), args.output) / "wsitrain_samples.csv"
        try:
            write_manifest(samples, mpath)
            print(f"samples listed in: {mpath}")
        except OSError as e:
            print(f"(could not write {mpath}: {e})")
    if shutil.which("kurtorank") is None:
        problems.append("kurtorank console script not found on PATH")
    try:
        import torch  # noqa
        print(f"cuda: {torch.cuda.is_available()} ({torch.cuda.device_count()} gpu)")
    except Exception:
        problems.append("torch not importable (GPU stack missing)")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  ! {p}")
        return 1
    print("\nOK — ready to run.")
    return 0


def _labels(values) -> tuple[str, ...] | None:
    """Accept both ``--drop-labels a b`` and ``--drop-labels a,b``."""
    if values is None:
        return None
    out: list[str] = []
    for v in values:
        out += [part.strip() for part in str(v).split(",") if part.strip()]
    return tuple(out)


def _stages(values) -> list[str]:
    """Accept both ``a b`` and ``a,b`` forms."""
    out: list[str] = []
    for v in values or ():
        out += [part.strip() for part in str(v).split(",") if part.strip()]
    unknown = [s for s in out if s not in STAGES]
    if unknown:
        raise SystemExit(
            f"unknown stage(s) {', '.join(unknown)}; choose from {', '.join(STAGES)}")
    return out


def _split_csv_list(values) -> list[str] | None:
    """Same flatten-to-list shape as ``_stages`` but no enum check.

    Note: previously this split on ``,`` to allow `--samples a,b` shorthand.
    That broke slide_id values that legitimately contain commas (the
    Xenium panel ``Cancer, pre-designed`` family); ``argparse`` with
    ``nargs="+"`` already accepts a comma-separated arg, so the extra
    split only adds incorrect behaviour. We now pass values through
    verbatim after stripping whitespace.
    """
    if values is None:
        return None
    out: list[str] = []
    for v in values:
        s = str(v).strip()
        if s:
            out.append(s)
    return out


# ---------------------------------------------------------------- flag groups

def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", required=True)
    p.add_argument("--tissue", default="pantissue")
    p.add_argument("--output", default=None)
    p.add_argument("--force", action="store_true",
                   help="re-run stages the manifest already marks done")
    p.add_argument("--config", type=Path, default=None, metavar="FILE",
                   help="YAML of settings, applied over the saved config and "
                        "under these flags; settings other commands own are "
                        "carried forward, not discarded")
    p.add_argument("--reset-config", action="store_true",
                   help="ignore the config an earlier command saved in --output "
                        "and start from the shipped defaults plus these flags")
    p.add_argument("--show-config", action="store_true",
                   help="list every setting and where its value came from")
    p.add_argument("--samples", action="extend", nargs="+", default=None,
                   metavar="SAMPLE_ID",
                   help="restrict the run to a subset of discovered sample_ids. "
                        "Used to shard work across GPUs/CPU pools: launch N "
                        "wsitrain processes with disjoint --samples lists and "
                        "the manifest records what each produced. The filter "
                        "is applied after the aligned/unaligned filter. "
                        "Repeatable or comma-separated.")
    p.add_argument("--nuclei-source", default=None, choices=CHOICES["nuclei_source"],
                   help="where training cell positions come from. "
                        "'xenium-coords' (default): Xenium centroid projected "
                        "to H&E pixels; skips segment. "
                        "'he-mask': segment on H&E, look up mask nucleus for "
                        "each Xenium cell (slower, matches legacy behaviour).")

    # Per-stage wipe flags: ``--redo-segment``, ``--redo-transfer``, ...,
    # ``--redo-report``. Repeatable. Each subparser registers its own copy
    # (argparse does not share argument groups across subparsers).
    from . import STAGES as _STAGES_FOR_REDO
    grp = p.add_argument_group("per-stage wipe (repeatable; one flag per stage)")
    for _s in _STAGES_FOR_REDO:
        grp.add_argument(f"--redo-{_s}", dest="_redos", action="append_const",
                          const=_s,
                          help=f"wipe {_s} artefacts and re-run, even if the "
                               "manifest says it is already done")
    # argparse ``append_const`` populates ``--redo-segment --redo-train`` as
    # a list under dest ``_redos``; we strip it from the cfg-resolver view
    # before persistence so the flag never lands in the run-config.


def _add_labelspace(p: argparse.ArgumentParser) -> None:
    p.add_argument("--task", default=None,
                   help="label space, e.g. pantissue | hne | pannuke")


def _add_annotate(p: argparse.ArgumentParser) -> None:
    p.add_argument("--markers-csv", type=Path, default=None,
                   help="marker panel CSV (default: kurtorank bundled)")
    p.add_argument("--top-k-markers", type=int, default=None,
                   help="keep the K most specific genes per subtype")


def _add_mpp(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mpp", type=float, default=None,
                   help="microns per pixel of the H&E")


def _add_tile_px(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tile-px", type=int, default=None, help="tile edge in pixels")


def _add_stardist_norm(p: argparse.ArgumentParser) -> None:
    p.add_argument("--stardist-normalization-pmin", type=float, default=None,
                   help="low percentile for StarDist input normalisation")
    p.add_argument("--stardist-normalization-pmax", type=float, default=None,
                   help="high percentile for StarDist input normalisation")


def _add_cellcls(p: argparse.ArgumentParser) -> None:
    p.add_argument("--object-detection", default=None,
                   choices=CHOICES["object_detection"],
                   help="end2end trains CellViT; stardist or cellpose trains a crop "
                        "classifier that wsinsight feeds with that detector")
    p.add_argument("--architecture", default=None,
                   help="torchvision classifier for --object-detection stardist|cellpose")
    p.add_argument("--patch-size-pixels", type=int, default=None,
                   help="cell crop edge, in pixels")
    p.add_argument("--patch-spacing-um-px", type=float, default=None,
                   help="microns per pixel the crop is resampled to")
    p.add_argument("--stain-normalization", dest="stain_normalization",
                   action="store_true", default=None,
                   help="Macenko-normalise crops, as wsinsight does at inference")
    p.add_argument("--no-stain-normalization", dest="stain_normalization",
                   action="store_false", help="store crops unnormalised")
    p.add_argument("--norm-sample-size", type=int, default=None,
                   help="cells sampled per slide to estimate the stain matrix")


def _add_cellcls_train(p: argparse.ArgumentParser) -> None:
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None, help="learning rate")
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--pretrained", action="store_true", default=None,
                   help="start from torchvision's ImageNet weights")
    p.add_argument("--num-workers", type=int, default=None)


def _add_model_id(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backbone", default=None, help="CellViT backbone, e.g. SAM-H-x40")
    p.add_argument("--fold", default=None, help="fold name, e.g. fold_0")


def _add_gpus(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpus", default=None,
                   help="GPU selection (Docker-style). 'all' (default) uses "
                        "every visible CUDA device for the segment stage and "
                        "the first device for train/validate. '0,1' selects "
                        "a specific subset. 'cpu' disables GPU; train/validate "
                        "are then skipped via --run-skip. See _gpu_id() in "
                        "configrender.py for the exact resolution rules.")


def _add_segment(p: argparse.ArgumentParser) -> None:
    p.add_argument("--segmenter", default=None, choices=list(CHOICES["segmenter"]))
    p.add_argument("--histoplus-geojson-dir", type=Path, default=None,
                   help="export-geojson/ directory from wsinsight run with a HistoPLUS model")
    p.add_argument("--cellpose-model", default=None, help="cellpose model name")
    p.add_argument("--stardist-model", default=None, help="stardist model name")
    p.add_argument("--stardist-model-dir", type=Path, default=None,
                   help="parent of the stardist model folder; avoids downloading "
                        "(env fallback: WSITRAIN_STARDIST_DIR, then KERAS_HOME)")
    # A bare store_true could never be taken back once saved into the config.
    cpu = p.add_mutually_exclusive_group()
    cpu.add_argument("--stardist-cpu", dest="stardist_cpu", action="store_const",
                     const=True,
                     help="run StarDist on CPU (no CUDA toolkit); torch keeps the GPU")
    cpu.add_argument("--no-stardist-cpu", dest="stardist_cpu", action="store_const",
                     const=False, help="run StarDist on the GPU (default)")
    p.set_defaults(stardist_cpu=None)
    p.add_argument("--diameter", type=float, default=None,
                   help="nucleus diameter in MICRONS (omit for auto)")
    p.add_argument("--cellpose-batch-size", type=int, default=None,
                   help="cellpose tile batch; lower (4/2/1) if GPU OOMs")
    p.add_argument("--cellpose-flow-threshold", type=float, default=None,
                   help="cellpose flow QC; 0 skips GPU flow check (avoids WSI OOM)")


def _add_transform(p: argparse.ArgumentParser) -> None:
    # Not transfer-only: dag drops unaligned samples from every stage, so
    # segment has to be told the same thing or it segments a different cohort.
    p.add_argument("--transform", default=None,
                   choices=list(CHOICES["transform"]))


def _add_transfer(p: argparse.ArgumentParser) -> None:
    p.add_argument("--match-radius-px", type=int, default=None,
                   help="nucleus lookup search radius in H&E px (0 = exact pixel)")
    p.add_argument("--min-match-rate", type=float, default=None,
                   help="drop slides whose registration matches fewer than this fraction")
    p.add_argument("--drop-labels", nargs="+", default=None, metavar="LABEL",
                   help="cell types to exclude; space- or comma-separated")


def _add_tile(p: argparse.ArgumentParser) -> None:
    p.add_argument("--min-cells", type=int, default=None,
                   help="drop tiles with fewer cells")
    p.add_argument("--bg-thresh", type=float, default=None,
                   help="drop tiles whose mean RGB exceeds this")
    p.add_argument("--overlap", type=float, default=None,
                   help="tile overlap fraction (0-1)")
    p.add_argument("--tile-workers", type=int, default=None,
                   help="OS processes to use for the tile stage (1 = serial). "
                        "Each worker handles one slide end-to-end; slides are "
                        "independent so there is no shared state to coordinate.")


def _add_split(p: argparse.ArgumentParser) -> None:
    p.add_argument("--val-frac", type=float, default=None, help="validation fraction")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--by-tile", dest="by_slide", action="store_const", const=False,
                      help="hold out a fraction of tiles from every slide (default)")
    mode.add_argument("--by-slide", dest="by_slide", action="store_const", const=True,
                      help="hold out whole slides")
    p.set_defaults(by_slide=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--weight-cap", type=float, default=None,
                   help="cap on inverse-frequency class weights")


def _add_train(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tune", type=int, default=None,
                   help="auto-tune iterations (0=off)")


# Flag groups per stage command. A shared group is repeated under every stage
# that reads it: split and train render the CellViT config, so they need the
# label space and the device on top of the model identity.
_STAGE_FLAGS = {
    "annotate": (_add_labelspace, _add_annotate),
    "segment": (_add_segment, _add_transform, _add_mpp, _add_gpus, _add_stardist_norm),
    "transfer": (_add_transfer, _add_transform, _add_labelspace, _add_mpp),
    "tile": (_add_tile, _add_tile_px),
    "crop": (_add_cellcls, _add_stardist_norm, _add_mpp),
    "split": (_add_split, _add_model_id, _add_labelspace, _add_gpus),
    "train": (_add_train, _add_model_id, _add_gpus, _add_cellcls_train),
    "validate": (_add_model_id,),
    "export": (_add_model_id, _add_tile_px),
    "report": (),
}

# `run` offers every stage's flags; kept here rather than inline in main() so
# _fields_for can read it back.
_RUN_FLAGS = (_add_labelspace, _add_annotate, _add_segment, _add_mpp, _add_transform,
              _add_transfer, _add_tile, _add_tile_px, _add_split, _add_train,
              _add_model_id, _add_gpus, _add_cellcls, _add_stardist_norm,
              _add_cellcls_train)


def _fields_for(command: str) -> set[str]:
    """Settings the command exposes, read off its own parser so a new flag
    cannot forget to register itself in a second list. ``input``/``tissue``/
    ``output`` come from _add_common; they are not RunConfig fields and would
    otherwise leak into ``source`` lookups in _print_config.
    """
    p = argparse.ArgumentParser(add_help=False)
    _add_common(p)
    for add in (_RUN_FLAGS if command == "run" else _STAGE_FLAGS.get(command, ())):
        add(p)
    return ({a.dest for a in p._actions}
            & set(RunConfig.__dataclass_fields__)
            - {"input", "tissue", "output"})


def _add_histoplus_export(p: argparse.ArgumentParser) -> None:
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--magnification", choices=("20x", "40x"), required=True)


def _add_cytoformer_export(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-dir", type=Path, required=True,
                   help="Directory with checkpoint.pth and organ_celltype_map.json")
    p.add_argument("--organ", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--detector", choices=("stardist", "cellpose"), default="stardist")
    p.add_argument("--cellpose-model", help="Local Cellpose checkpoint path")


def parser_for(command: str) -> argparse.ArgumentParser:
    """The flags a command accepts, assembled exactly as ``main`` does.

    The MCP schema reflects this rather than restating it: the hand-written
    copy it replaced had drifted to naming flags the CLI rejects.
    """
    p = argparse.ArgumentParser(add_help=False)
    if command == "check":
        p.add_argument("--input", required=True)
        p.add_argument("--tissue", default="pantissue")
        p.add_argument("--output", default=None)
        return p
    if command == "export-histoplus":
        _add_histoplus_export(p)
        return p
    if command == "export-cytoformer":
        _add_cytoformer_export(p)
        return p
    _add_common(p)
    for add in (_RUN_FLAGS if command == "run" else _STAGE_FLAGS.get(command, ())):
        add(p)
    if command == "run":
        p.add_argument("--run-skip", action="extend", nargs="+", default=[],
                       metavar="STAGE", help="run everything EXCEPT these stages")
    return p


_STAGE_HELP = {
    "annotate": "Label cells with kurtorank.",
    "segment": "Segment nuclei on each H&E.",
    "transfer": "Join cell labels onto the H&E nuclei.",
    "tile": "Cut labelled slides into training tiles.",
    "crop": "Cut one centred crop per cell (non-end-to-end models).",
    "split": "Build train/val lists and the CellViT config.",
    "train": "Train the CellViT classifier head.",
    "validate": "Score the trained head and write the confusion matrix.",
    "export": "Promote the best checkpoint to a deployable model.",
    "export-histoplus": "Convert an authorized HistoPLUS checkpoint to a WSInsight bundle.",
    "export-cytoformer": "Convert an authorized CytoFormer checkpoint to a WSInsight bundle.",
    "report": "Summarise the run.",
}

_OVERRIDE_FIELDS = (
    "segmenter", "gpus", "transform", "tune", "task", "match_radius_px",
    "histoplus_geojson_dir",
    "min_match_rate", "cellpose_batch_size", "cellpose_flow_threshold",
    "cellpose_model", "stardist_model", "stardist_model_dir", "stardist_cpu",
    "diameter", "tile_px", "mpp", "min_cells", "bg_thresh", "overlap",
    "tile_workers",
    "val_frac", "by_slide", "seed", "weight_cap", "backbone", "fold",
    "markers_csv", "top_k_markers",
    "object_detection", "architecture", "patch_size_pixels",
    "patch_spacing_um_px", "stain_normalization", "norm_sample_size",
    "stardist_normalization_pmin", "stardist_normalization_pmax",
    "nuclei_source",
    "epochs", "batch_size", "lr", "weight_decay", "pretrained", "num_workers",
)


def _origin(field: str, label: str, cfg, config_path) -> str:
    if label == "flag":
        return ("--by-tile/--by-slide" if field == "by_slide"
                else "--" + field.replace("_", "-"))
    if label == "config":
        return f"--config {Path(config_path).name}"
    if label == "saved":
        return resolved_config_path(cfg.output, cfg.tissue).name
    return "default"


def _print_config(command, cfg, source, config_path, show_all) -> None:
    mine = _fields_for(command)
    values = cfg.to_dict()
    shown = sorted(f for f in mine if show_all or source.get(f) != "default")
    # Settings this command does not read still travel with the run, so say so
    # rather than leaving them looking ignored.
    carried = sorted(f for f in source if f not in mine and source[f] != "default")

    print(f"[config] {command}  tissue={cfg.tissue}")
    width = max((len(f) for f in shown), default=0)
    for f in shown:
        print(f"  {f:<{width}} = {values[f]!s:<22} "
              f"({_origin(f, source[f], cfg, config_path)})")
    n_default = sum(1 for f in mine if source.get(f) == "default")
    if n_default and not show_all:
        print(f"  ({n_default} more at their shipped defaults)")
    if carried:
        print(f"  carried for later stages: {' '.join(carried)}")


def _cmd_run(args) -> int:
    # Absent on a stage command that does not expose the flag; the resolver
    # then falls back to the saved config, and only then to the shipped default.
    overrides = {name: getattr(args, name, None) for name in _OVERRIDE_FIELDS}
    overrides["drop_labels"] = _labels(getattr(args, "drop_labels", None))

    output = Path(args.output) if args.output else None
    base = ({} if getattr(args, "reset_config", False)
            else load_resolved(Path(args.input), args.tissue, output))
    config_path = getattr(args, "config", None)
    config = load_config_file(config_path) if config_path else None
    cfg, source = resolve_config(Path(args.input), args.tissue, output,
                                 overrides=overrides, base=base, config=config)
    _print_config(getattr(args, "only", None) or "run", cfg, source, config_path,
                  getattr(args, "show_config", False))
    check_effective(cfg, source)
    from . import dag
    from .dag import run as _dag_run
    redos = set(getattr(args, "_redos", None) or ())
    if args.force:
        # ``--force`` always wipes everything; --redo-* adds fine
        # control but never narrows the wipe. The actual wipe
        # happens inside dag.run so users see one log line per stage
        # being invalidated rather than two passes.
        redos = None  # signal: wipe everything
    return _dag_run(cfg, only=getattr(args, "only", None),
                     skip=_stages(getattr(args, "run_skip", None)),
                     force=args.force,
                     samples=_split_csv_list(getattr(args, "samples", None)),
                     redo=(None if args.force else redos))



def _cmd_schema(args) -> int:
    import json

    from wsitrain.mcp.schema import discover_commands, get_command

    commands = {}
    for name in discover_commands():
        commands[name] = {
            "name": name,
            "help": _STAGE_HELP.get(name, ""),
            "params": get_command(name),
        }
    payload = json.dumps({"schema_version": 1, "commands": commands},
                         indent=2, sort_keys=True, default=str)
    if getattr(args, "output_path", None):
        with open(args.output_path, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    else:
        print(payload)
    return 0


def _cmd_export_histoplus(args) -> int:
    from .histoplus_export import export_bundle

    try:
        export_bundle(args.weights, args.output, args.magnification)
    except (ImportError, OSError, RuntimeError, ValueError, AssertionError) as exc:
        raise SystemExit(f"HistoPLUS checkpoint export failed: {exc}") from exc
    return 0


def _cmd_export_cytoformer(args) -> int:
    from .cytoformer_export import export_bundle

    try:
        export_bundle(
            args.model_dir,
            args.output,
            args.organ,
            args.detector,
            args.cellpose_model,
        )
    except (ImportError, OSError, RuntimeError, ValueError, AssertionError) as exc:
        raise SystemExit(f"CytoFormer checkpoint export failed: {exc}") from exc
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        "wsitrain",
        description="Train WSInsight cell classifiers and export model bundles.",
    )
    p.add_argument("--version", action="version", version=f"wsitrain {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="Preflight: validate input + environment.")
    c.add_argument("--input", required=True)
    c.add_argument("--tissue", default="pantissue")
    c.add_argument("--output", default=None)
    c.set_defaults(fn=_cmd_check)

    eh = sub.add_parser(
        "export-histoplus",
        help="Convert an authorized HistoPLUS checkpoint to a WSInsight bundle.",
    )
    _add_histoplus_export(eh)
    eh.set_defaults(fn=_cmd_export_histoplus)

    ec = sub.add_parser(
        "export-cytoformer",
        help="Convert an authorized CytoFormer checkpoint to a WSInsight bundle.",
    )
    _add_cytoformer_export(ec)
    ec.set_defaults(fn=_cmd_export_cytoformer)

    r = sub.add_parser("run", help="Run the end-to-end training pipeline.")
    _add_common(r)
    for add in _RUN_FLAGS:
        add(r)
    r.add_argument("--run-skip", action="extend", nargs="+", default=[],
                   metavar="STAGE", help="run everything EXCEPT these stages")
    r.epilog = ("stages run in this order: " + " \u2192 ".join(STAGES)
                + ". --run-skip takes space- or comma-separated names; each stage "
                  "is also a command of its own.")
    r.set_defaults(fn=_cmd_run)

    for stage in STAGES:
        sp = sub.add_parser(stage, help=_STAGE_HELP[stage])
        _add_common(sp)
        for add in _STAGE_FLAGS[stage]:
            add(sp)
        sp.epilog = ("flags this stage does not take are carried over from the "
                     "config an earlier command wrote into --output; the stages "
                     "this one depends on must already be done.")
        # A stage command is `run` narrowed to one stage.
        sp.set_defaults(fn=_cmd_run, only=stage)

    sc = sub.add_parser(
        "schema",
        help="Emit a machine-readable JSON schema of every wsitrain subcommand.")
    sc.add_argument("--output", dest="output_path", default=None,
                    help="Write the schema JSON to this file instead of stdout.")
    sc.set_defaults(fn=_cmd_schema)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
