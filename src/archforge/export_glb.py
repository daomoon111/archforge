"""Zero-heavy-dependency glTF 2.0 Binary (.glb) exporter using pure Python + numpy."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .compiler import CompiledModel
from .sandbox_3d import MATERIAL_PALETTE, _tessellate_to_threejs

GLB_MAGIC = 0x46546C67  # "glTF"
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # "JSON"
CHUNK_TYPE_BIN = 0x004E4942  # "BIN\0"

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
COMPONENT_TYPE_FLOAT = 5126
COMPONENT_TYPE_UNSIGNED_INT = 5125


def _srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _hex_to_linear_rgba(hex_color: str, opacity: float) -> list[float]:
    h = hex_color.lstrip("#")
    r = _srgb_channel_to_linear(int(h[0:2], 16) / 255.0)
    g = _srgb_channel_to_linear(int(h[2:4], 16) / 255.0)
    b = _srgb_channel_to_linear(int(h[4:6], 16) / 255.0)
    return [round(r, 5), round(g, 5), round(b, 5), round(float(opacity), 4)]


def _compute_vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals for an indexed triangle mesh."""
    normals = np.zeros_like(positions, dtype=np.float32)
    if indices.size == 0 or positions.size == 0:
        return normals
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], face_normals)
    np.add.at(normals, tris[:, 1], face_normals)
    np.add.at(normals, tris[:, 2], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    zero_mask = lengths[:, 0] < 1e-8
    lengths[zero_mask] = 1.0
    normals /= lengths
    normals[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return normals


def _append_to_bin(bin_chunks: list[bytes], current_offset: int, data: bytes) -> tuple[int, int]:
    """Append 4-byte aligned bytes to BIN buffer and return (byte_offset, new_offset)."""
    pad = (4 - (current_offset % 4)) % 4
    if pad:
        bin_chunks.append(b"\x00" * pad)
        current_offset += pad
    byte_offset = current_offset
    bin_chunks.append(data)
    current_offset += len(data)
    return byte_offset, current_offset


def build_glb_bytes(model: CompiledModel, tolerance: float = 0.06) -> tuple[bytes, dict[str, Any]]:
    """Pack a CompiledModel into a standard glTF 2.0 binary (.glb) buffer (Y-up, meters)."""
    bin_chunks: list[bytes] = []
    bin_offset = 0

    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    material_index_by_name: dict[str, int] = {}
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    total_vertices = 0
    total_triangles = 0

    def get_material_idx(mat_name: str) -> int:
        if mat_name in material_index_by_name:
            return material_index_by_name[mat_name]
        pal = MATERIAL_PALETTE.get(mat_name, MATERIAL_PALETTE["warm_stone"])
        opacity = float(pal.get("opacity", 1.0))
        is_transparent = mat_name == "glass" or opacity < 0.99
        mat_def: dict[str, Any] = {
            "name": mat_name,
            "pbrMetallicRoughness": {
                "baseColorFactor": _hex_to_linear_rgba(str(pal["color"]), opacity),
                "metallicFactor": float(pal.get("metalness", 0.05)),
                "roughnessFactor": float(pal.get("roughness", 0.8)),
            },
            "doubleSided": True,
            "alphaMode": "BLEND" if is_transparent else "OPAQUE",
        }
        idx = len(materials)
        materials.append(mat_def)
        material_index_by_name[mat_name] = idx
        return idx

    for el in model.elements:
        tess = _tessellate_to_threejs(el, tolerance=tolerance)
        pos_flat = tess["positions"]
        idx_flat = tess["indices"]
        if not pos_flat or not idx_flat:
            continue

        pos_arr = np.asarray(pos_flat, dtype=np.float32).reshape(-1, 3)
        idx_arr = np.asarray(idx_flat, dtype=np.uint32)
        norm_arr = _compute_vertex_normals(pos_arr, idx_arr)

        pos_bytes = pos_arr.tobytes()
        norm_bytes = norm_arr.tobytes()
        idx_bytes = idx_arr.tobytes()

        pos_off, bin_offset = _append_to_bin(bin_chunks, bin_offset, pos_bytes)
        pos_bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": pos_off,
                "byteLength": len(pos_bytes),
                "target": ARRAY_BUFFER,
            }
        )
        pos_acc_idx = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv_idx,
                "componentType": COMPONENT_TYPE_FLOAT,
                "count": int(pos_arr.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in pos_arr.min(axis=0)],
                "max": [float(x) for x in pos_arr.max(axis=0)],
            }
        )

        norm_off, bin_offset = _append_to_bin(bin_chunks, bin_offset, norm_bytes)
        norm_bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": norm_off,
                "byteLength": len(norm_bytes),
                "target": ARRAY_BUFFER,
            }
        )
        norm_acc_idx = len(accessors)
        accessors.append(
            {
                "bufferView": norm_bv_idx,
                "componentType": COMPONENT_TYPE_FLOAT,
                "count": int(norm_arr.shape[0]),
                "type": "VEC3",
            }
        )

        idx_off, bin_offset = _append_to_bin(bin_chunks, bin_offset, idx_bytes)
        idx_bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": idx_off,
                "byteLength": len(idx_bytes),
                "target": ELEMENT_ARRAY_BUFFER,
            }
        )
        idx_acc_idx = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv_idx,
                "componentType": COMPONENT_TYPE_UNSIGNED_INT,
                "count": int(idx_arr.size),
                "type": "SCALAR",
                "min": [int(idx_arr.min())],
                "max": [int(idx_arr.max())],
            }
        )

        mat_idx = get_material_idx(el.material)
        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": el.id,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc_idx,
                            "NORMAL": norm_acc_idx,
                        },
                        "indices": idx_acc_idx,
                        "material": mat_idx,
                        "mode": 4,  # TRIANGLES
                    }
                ],
            }
        )

        nodes.append(
            {
                "name": el.id,
                "mesh": mesh_idx,
                "extras": {
                    "source_id": el.source_id,
                    "kind": el.kind,
                    "category": el.category,
                    "level": el.level,
                    "material": el.material,
                    "volume_m3": el.volume,
                },
            }
        )

        total_vertices += int(pos_arr.shape[0])
        total_triangles += int(idx_arr.size // 3)

    # Pad final BIN chunk to 4-byte alignment
    bin_pad = (4 - (bin_offset % 4)) % 4
    if bin_pad:
        bin_chunks.append(b"\x00" * bin_pad)
        bin_offset += bin_pad
    bin_data = b"".join(bin_chunks)

    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "archforge v0.2 (OpenCASCADE/build123d -> glTF 2.0)",
        },
        "scene": 0,
        "scenes": [
            {
                "name": model.gene.name,
                "nodes": list(range(len(nodes))),
            }
        ],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_data)}],
    }

    json_bytes = json.dumps(gltf_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    header = struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_length)
    json_chunk_header = struct.pack("<II", len(json_bytes), CHUNK_TYPE_JSON)
    bin_chunk_header = struct.pack("<II", len(bin_data), CHUNK_TYPE_BIN)

    glb_bytes = b"".join([header, json_chunk_header, json_bytes, bin_chunk_header, bin_data])
    stats = {
        "node_count": len(nodes),
        "mesh_count": len(meshes),
        "material_count": len(materials),
        "vertex_count": total_vertices,
        "triangle_count": total_triangles,
        "glb_bytes": len(glb_bytes),
    }
    return glb_bytes, stats


def export_glb(model: CompiledModel, out_path: Path, tolerance: float = 0.06) -> dict[str, Any]:
    """Export a CompiledModel to a binary glTF 2.0 (.glb) file and return stats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    glb_bytes, stats = build_glb_bytes(model, tolerance=tolerance)
    out_path.write_bytes(glb_bytes)
    return {"status": "ok", "out_path": str(out_path), "format": "glb", "version": 2, **stats}
