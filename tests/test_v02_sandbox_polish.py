"""v0.2 Final Polish tests: 1.7m walkthrough mode, Z-up AI copy capsule, and portfolio rendering config."""

from __future__ import annotations

import json
import re
from pathlib import Path

from archforge.compiler import compile_gene
from archforge.sandbox_3d import build_sandbox_html
from archforge.schema import parse_design_gene


def test_sandbox_v02_walkthrough_zup_copy_and_rendering_polish() -> None:
    raw = {
        "name": "PolishCheck",
        "units": "m",
        "levels": [
            {"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.5},
            {"id": "L2", "name": "Gallery", "elevation": 4.5, "floor_to_floor": 4.5},
        ],
        "elements": [
            {
                "id": "slab_l1",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "travertine",
                "profile": {"kind": "rectangle", "width": 10.0, "depth": 8.0, "center": [1.0, 2.0]},
                "z_base": -0.3,
                "height": 0.3,
            },
            {
                "id": "col_gallery",
                "kind": "extrude",
                "category": "column",
                "level": "L2",
                "material": "warm_stone",
                "profile": {"kind": "rectangle", "width": 0.6, "depth": 0.8, "center": [2.0, 3.0]},
                "z_base": 4.5,
                "height": 4.0,
            },
            {
                "id": "site_ground",
                "kind": "site_base",
                "level": "L1",
                "contours": [
                    {"z": -0.3, "thickness": 1.0, "polygon": [[-12, -10], [12, -10], [12, 10], [-12, 10]]}
                ],
            },
        ],
    }

    model = compile_gene(parse_design_gene(raw))
    html, _ = build_sandbox_html(model)

    # 1. Walkthrough mode assertions
    assert 'id="btn-walk"' in html
    assert 'id="walk-bar"' in html
    assert "function setWalkMode(" in html
    assert "function updateWalkMovement(" in html
    assert "function renderWalkLevels(" in html
    assert "requestPointerLock" in html
    assert "walkDragActive" in html
    assert "+ 1.7" in html

    # 2. Click-to-inspect AI copy capsule + offline clipboard fallback
    assert 'id="pick-capsule"' in html
    assert 'id="btn-copy-ai"' in html
    assert "function formatAiElementRef(" in html
    assert "[构件引用]" in html
    assert "navigator.clipboard.writeText" in html
    assert 'document.execCommand("copy")' in html
    assert 'r.data.category !== "site"' in html

    # 3. Portfolio rendering polish assertions
    assert "THREE.ACESFilmicToneMapping" in html
    assert "THREE.SRGBColorSpace" in html
    assert "FogExp2" in html
    assert "function updateShadowFrustum(" in html
    assert "sunLight.shadow.mapSize.width = 2048;" in html
    assert "sunLight.shadow.normalBias = 0.04;" in html
    assert "sunLight.shadow.bias = -0.0004;" in html

    # 4. Verify Python-serialized Z-up architectural center & size metadata (NOT Y-up)
    m = re.search(r"const SCENE_DATA = (\{.*?\});", html, flags=re.S)
    assert m is not None
    scene_json = json.loads(m.group(1))
    by_id = {mesh["id"]: mesh for mesh in scene_json["meshes"]}
    col = by_id["col_gallery"]
    # Column centered at X=2.0, Y=3.0, Z in [4.5, 8.5] -> Z-up center=(2.0, 3.0, 6.5), size=(0.6, 0.8, 4.0)
    assert col["arch_center_zup"] == [2.0, 3.0, 6.5]
    assert col["arch_size_zup"] == [0.6, 0.8, 4.0]
