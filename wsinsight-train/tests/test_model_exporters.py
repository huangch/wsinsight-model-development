import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from wsitrain.cli import main
from wsitrain.cytoformer_export import export_bundle as export_cytoformer
from wsitrain.histoplus_export import export_bundle as export_histoplus


class FakeHistoPLUS(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        return {"np": batch[:, :2] + self.bias, "hv": batch[:, :2], "tp": batch}


def test_histoplus_export_writes_runnable_bundle(tmp_path, monkeypatch):
    original = FakeHistoPLUS().eval()
    with torch.no_grad():
        original.bias.fill_(0.75)
    checkpoint = tmp_path / "weights.pt"
    torch.save(original.state_dict(), checkpoint)

    variant = SimpleNamespace(
        class_mapping={2: "Lymphocytes", 0: "Background", 1: "Cancer cell"},
        mpp=0.25,
        output_layers=[3, 5, 7, 11],
        train_image_size=16,
        mean=(0.7, 0.6, 0.7),
        std=(0.2, 0.2, 0.2),
        module_fn=lambda *_: FakeHistoPLUS(),
    )
    with monkeypatch.context() as patches:
        patches.setitem(
            sys.modules,
            "histoplus.helpers.constants",
            SimpleNamespace(INFERENCE_TILE_SIZE=16, INFERENCE_TILE_OVERLAP=2),
        )
        patches.setitem(
            sys.modules,
            "histoplus.helpers.hub",
            SimpleNamespace(
                histoplus_cellvit_segmentor_20x=variant,
                histoplus_cellvit_segmentor_40x=variant,
            ),
        )
        bundle = tmp_path / "bundle"
        export_histoplus(checkpoint, bundle, "40x")

    config = json.loads((bundle / "config.json").read_text())
    assert config["class_names"] == ["Background", "Cancer cell", "Lymphocytes"]
    assert config["spacing_um_px"] == 0.25
    assert config["object_detection"]["name"] == "end2end"
    assert config["halo_size_pixels"] == 0
    assert config["overlap_size_pixels"] == 4
    exported = torch.jit.load(str(bundle / "torchscript_model.pt"))
    batch = torch.rand(3, 3, 16, 16)
    torch.testing.assert_close(exported(batch), original(batch))


ORGANS = ["breast", "lung"]
GLOBAL = ["Endothelium", "Lymphocyte", "Stroma", "tumor"]
ORGAN_CELLTYPES = {
    "breast": ["Lymphocyte", "Stroma", "tumor"],
    "lung": ["Endothelium", "tumor"],
}


class FakeCellClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.uni_encoder = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 6)
        )
        self.feat_norm = torch.nn.LayerNorm(6)
        self.head = torch.nn.Module()
        self.head.heads = torch.nn.ModuleList(
            torch.nn.Linear(6, len(ORGAN_CELLTYPES[organ])) for organ in ORGANS
        )

    def forward(self, images, organ_ids):
        features = self.feat_norm(self.uni_encoder(images))
        outputs = features.new_full((images.shape[0], len(GLOBAL)), -1e4)
        for organ_id in torch.unique(organ_ids).tolist():
            rows = (organ_ids == organ_id).nonzero(as_tuple=True)[0]
            columns = torch.tensor(
                [GLOBAL.index(name) for name in ORGAN_CELLTYPES[ORGANS[organ_id]]]
            )
            outputs[rows.unsqueeze(1), columns.unsqueeze(0)] = self.head.heads[
                organ_id
            ](features[rows])
        return outputs


@pytest.fixture
def cytoformer_checkpoint(tmp_path, monkeypatch):
    torch.manual_seed(0)
    original = FakeCellClassifier().eval()
    model_dir = tmp_path / "cytoformer"
    model_dir.mkdir()
    torch.save(original.state_dict(), model_dir / "checkpoint.pth")
    (model_dir / "organ_celltype_map.json").write_text("{}")

    common = SimpleNamespace(
        ORGANS=ORGANS,
        ORGAN_IDX={organ: index for index, organ in enumerate(ORGANS)},
        ORGAN_CELLTYPES=ORGAN_CELLTYPES,
        CLASS_IDX={name: index for index, name in enumerate(GLOBAL)},
    )
    package = ModuleType("cytoformer")
    package.common = common
    monkeypatch.setitem(sys.modules, "cytoformer", package)
    monkeypatch.setitem(sys.modules, "cytoformer.common", common)
    monkeypatch.setitem(
        sys.modules,
        "cytoformer.model",
        SimpleNamespace(CellClassifier=FakeCellClassifier),
    )
    monkeypatch.setattr("wsitrain.cytoformer_export.INPUT_PX", 8)
    return model_dir, original


def test_cytoformer_export_writes_organ_specific_cellpose_bundle(
    cytoformer_checkpoint, tmp_path
):
    model_dir, original = cytoformer_checkpoint
    bundle = tmp_path / "bundle"
    export_cytoformer(
        model_dir,
        bundle,
        "breast",
        detector="cellpose",
        cellpose_model="/models/cpsam_v2",
    )

    config = json.loads((bundle / "config.json").read_text())
    assert config["class_names"] == ["Lymphocyte", "Stroma", "tumor"]
    assert config["object_based"] is True
    assert config["object_detection"] == {
        "name": "cellpose",
        "model": "/models/cpsam_v2",
        "diameter_um": None,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "batch_size": 8,
    }
    assert config["patch_size_pixels"] * config["spacing_um_px"] == pytest.approx(56.0)
    exported = torch.jit.load(str(bundle / "torchscript_model.pt"))
    batch = torch.rand(3, 3, 8, 8)
    expected = original(batch, torch.zeros(3, dtype=torch.long))[:, [1, 2, 3]]
    torch.testing.assert_close(exported(batch), expected)


def test_cytoformer_rejects_unknown_organ_and_cellpose_without_model(
    cytoformer_checkpoint, tmp_path
):
    model_dir, _ = cytoformer_checkpoint
    with pytest.raises(ValueError, match="Unknown organ"):
        export_cytoformer(model_dir, tmp_path / "unknown", "heart")
    with pytest.raises(ValueError, match="--cellpose-model"):
        export_cytoformer(
            model_dir, tmp_path / "missing-model", "breast", detector="cellpose"
        )


def test_model_export_cli_commands_forward_arguments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "wsitrain.histoplus_export.export_bundle",
        lambda *args: calls.append(("histoplus", args)),
    )
    monkeypatch.setattr(
        "wsitrain.cytoformer_export.export_bundle",
        lambda *args: calls.append(("cytoformer", args)),
    )

    assert (
        main(
            [
                "export-histoplus",
                "--weights",
                str(tmp_path / "histoplus.pt"),
                "--magnification",
                "20x",
                "--output",
                str(tmp_path / "histoplus-bundle"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "export-cytoformer",
                "--model-dir",
                str(tmp_path / "cytoformer"),
                "--organ",
                "colon",
                "--detector",
                "cellpose",
                "--cellpose-model",
                "/models/cpsam_v2",
                "--output",
                str(tmp_path / "cytoformer-bundle"),
            ]
        )
        == 0
    )
    assert calls == [
        (
            "histoplus",
            (tmp_path / "histoplus.pt", tmp_path / "histoplus-bundle", "20x"),
        ),
        (
            "cytoformer",
            (
                tmp_path / "cytoformer",
                tmp_path / "cytoformer-bundle",
                "colon",
                "cellpose",
                "/models/cpsam_v2",
            ),
        ),
    ]
