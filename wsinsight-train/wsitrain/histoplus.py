"""Rasterize nuclear contours exported by ``wsinsight run --export-geojson``."""

import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw

# Contour vertices sit on pixel edges, so a nucleus touching the border may
# reach one pixel past it; anything further was segmented on another image.
_EDGE_TOLERANCE_PX = 1.0


def find_geojson(source: Path, sample_id: str, he: Path) -> Path:
    """WSInsight names exports after the slide; accept the sample id too."""
    candidates = [source / f"{sample_id}.geojson", source / f"{Path(he).stem}.geojson"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No WSInsight GeoJSON for sample "
        f"{sample_id!r}; looked for {', '.join(str(p) for p in candidates)}"
    )


def _polygons(geom: dict) -> list[list]:
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return list(geom["coordinates"])
    raise ValueError(f"unsupported geometry type {geom['type']!r}")


def import_mask(geojson: Path, he: Path) -> np.ndarray:
    with tifffile.TiffFile(he) as slide:
        series = slide.series[0]
        axes = dict(zip(series.axes, series.shape, strict=True))
        width, height = axes["X"], axes["Y"]

    try:
        data = json.loads(geojson.read_text())
        if data["type"] != "FeatureCollection":
            raise ValueError("Expected a GeoJSON FeatureCollection")
        image = Image.new("I", (width, height))
        draw = ImageDraw.Draw(image)
        label = 0
        for index, feature in enumerate(data["features"], start=1):
            object_type = (feature.get("properties") or {}).get("objectType")
            if object_type not in (None, "detection", "cell"):
                continue
            geom = feature.get("geometry")
            if geom is None:
                continue
            label += 1
            for rings in _polygons(geom):
                points = np.asarray(rings[0], dtype=np.float64)
                if (
                    points.min() < -_EDGE_TOLERANCE_PX
                    or points[:, 0].max() > width + _EDGE_TOLERANCE_PX
                    or points[:, 1].max() > height + _EDGE_TOLERANCE_PX
                ):
                    raise ValueError(
                        f"Detection {index} lies outside the H&E ({width}, {height}); "
                        "was it segmented on a different image?"
                    )
                draw.polygon([tuple(p) for p in rings[0]], fill=label)
                for hole in rings[1:]:
                    draw.polygon([tuple(p) for p in hole], fill=0)
        return np.asarray(image)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid WSInsight detection file {geojson}: {exc}") from exc
