import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from wsitrain import paths
from wsitrain.config import RunConfig
from wsitrain.stages import segment


def _feature(geometry, object_type="detection"):
    return {"type": "Feature", "geometry": geometry,
            "properties": {"objectType": object_type}}


def test_segment_rasterizes_wsinsight_export_on_he_grid(tmp_path):
    he = tmp_path / "slide.tif"
    tifffile.imwrite(he, np.zeros((3, 12, 20), dtype=np.uint8),
                     photometric="rgb", planarconfig="separate")
    source = tmp_path / "export-geojson"
    source.mkdir()
    # WSInsight names the export after the slide, not the sample.
    prediction = source / "slide.geojson"
    data = {"type": "FeatureCollection", "features": [
        _feature({"type": "Polygon", "coordinates": [
            [[10, 2], [16, 2], [16, 9], [10, 9], [10, 2]],
            [[12, 4], [14, 4], [14, 7], [12, 7], [12, 4]],
        ]}),
        _feature(None),
        _feature({"type": "Polygon", "coordinates": [
            [[0, 0], [20, 0], [20, 12], [0, 12], [0, 0]],
        ]}, object_type="annotation"),
        _feature({"type": "MultiPolygon", "coordinates": [
            [[[1, 1], [4, 1], [4, 4], [1, 4], [1, 1]]],
            [[[1, 8], [4, 8], [4, 11], [1, 11], [1, 8]]],
        ]}),
    ]}
    prediction.write_text(json.dumps(data))
    out = tmp_path / "out"
    cfg = RunConfig(tmp_path, "test", out, segmenter="histoplus",
                    histoplus_geojson_dir=source, nuclei_source="he-mask")
    samples = [SimpleNamespace(sample_id="sample", he=he)]

    assert segment(cfg, samples, out)["nuclei_per_sample"] == {"sample": 2}
    mask = np.load(paths.masks_dir(out, "test") / "sample.npy")
    assert mask.shape == (12, 20)
    assert mask[3, 11] == 1
    assert mask[5, 13] == 0          # hole
    assert mask[2, 2] == 2 and mask[9, 2] == 2
    assert mask[6, 7] == 0           # annotations are not nuclei

    data["features"].append(_feature({"type": "Polygon", "coordinates": [
        [[30, 2], [34, 2], [34, 6], [30, 6], [30, 2]],
    ]}))
    prediction.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outside the H&E"):
        segment(cfg, samples, out)
