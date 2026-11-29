"""GeoJSON serializer for annotation records.

Output matches the schema of the existing 1775925810686-report.geojson exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import shapely.geometry

from annotation_tool.data.project import AnnotationRecord, exported_image_name, MANUAL_POLYGON_BASE
from annotation_tool.data.io import atomic_write_json


class GeoJSONWriter:
    @staticmethod
    def write(
        annotations: dict[int, AnnotationRecord],
        gdf: gpd.GeoDataFrame,
        output_path: Path,
    ):
        features = []
        for i, (shp_idx, rec) in enumerate(sorted(annotations.items()), start=1):
            # Manual polygons (drawn by user) have no shapefile entry.
            # Also fall back to a point when shp_idx is outside the shapefile
            # range (defensive: an out-of-range index must never crash a save).
            if shp_idx >= MANUAL_POLYGON_BASE or shp_idx >= len(gdf) or shp_idx < 0:
                if not (shp_idx >= MANUAL_POLYGON_BASE):
                    import sys
                    print(f"WARN geojson_writer: shp_idx {shp_idx} out of range "
                          f"(gdf has {len(gdf)} rows) — writing point geometry",
                          file=sys.stderr)
                if rec.longitude or rec.latitude:
                    geom_dict = {
                        "type": "Point",
                        "coordinates": [rec.longitude, rec.latitude],
                    }
                else:
                    geom_dict = None
            else:
                geom = gdf.geometry.iloc[shp_idx]

                # Always output as MultiPolygon to match existing report format
                if geom.geom_type == "Polygon":
                    ring = list(map(list, geom.exterior.coords))
                    geom_dict = {"type": "MultiPolygon", "coordinates": [[ring]]}
                elif geom.geom_type == "MultiPolygon":
                    geom_dict = shapely.geometry.mapping(geom)
                else:
                    geom_dict = shapely.geometry.mapping(geom)

            feature = {
                "type": "Feature",
                "geometry": geom_dict,
                "properties": {
                    "Anomaly": rec.anomaly,
                    "Longitude": str(rec.longitude),
                    "Latitude": str(rec.latitude),
                    "Date": rec.date,
                    "Time": rec.time,
                    "Image name": exported_image_name(rec),
                    "Hotspot": str(rec.delta_t),
                    "Block": rec.block,
                    "ID": rec.panel_id_full,
                    "Rack": rec.rack,
                    "Panel": rec.panel,
                    "Module": rec.module,
                    "row": rec.row,
                    "col": rec.col,
                    "Make": "",
                    "Watt": "",
                    "pixel_coords": rec.pixel_coords,
                    "name": str(i),
                },
            }
            features.append(feature)

        geojson = {
            "type": "FeatureCollection",
            "name": "report",
            "crs": {
                "type": "name",
                "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
            },
            "features": features,
        }
        atomic_write_json(output_path, geojson)
