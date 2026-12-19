"""Optional Revit bridge: export compiled archforge 3D models to standard IFC4 (meters)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .compiler import CompiledModel

CATEGORY_TO_IFC: dict[str, str] = {
    "slab": "IfcSlab",
    "wall": "IfcWall",
    "arcade": "IfcWall",
    "column": "IfcColumn",
    "stair": "IfcStair",
    "roof": "IfcRoof",
    "skylight": "IfcCurtainWall",
    "curtain_wall": "IfcCurtainWall",
    "railing": "IfcRailing",
    "monument": "IfcBuildingElementProxy",
    "mass": "IfcBuildingElementProxy",
    "figure": "IfcBuildingElementProxy",
}


def export_ifc4(model: CompiledModel, out_path: Path, tolerance: float = 0.08) -> dict[str, Any]:
    """Export CompiledModel to a standard IFC4 file with explicit metric units (meters)."""
    try:
        import ifcopenshell
        import ifcopenshell.api
    except ImportError as exc:
        raise RuntimeError(
            "ifcopenshell is not installed. Install with `pip install ifcopenshell` to export IFC4."
        ) from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)

    ifc = ifcopenshell.api.run("project.create_file", version="IFC4")
    project = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcProject", name=model.gene.name)
    ifcopenshell.api.run(
        "unit.assign_unit",
        ifc,
        length={"is_metric": True, "raw": "METERS"},
        area={"is_metric": True, "raw": "SQUARE_METERS"},
        volume={"is_metric": True, "raw": "CUBIC_METERS"},
    )

    context = ifcopenshell.api.run("context.add_context", ifc, context_type="Model")
    body_ctx = ifcopenshell.api.run(
        "context.add_context",
        ifc,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=context,
    )

    site = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcBuilding", name=model.gene.name)
    ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=site, products=[building])

    # Create storeys
    storeys: dict[str, Any] = {}
    for lv in model.gene.levels:
        st = ifcopenshell.api.run(
            "root.create_entity", ifc, ifc_class="IfcBuildingStorey", name=f"{lv.id} - {lv.name}"
        )
        st.Elevation = float(lv.elevation)
        ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=building, products=[st])
        storeys[lv.id] = st

    def _get_storey(level_id: str) -> Any:
        if level_id not in storeys:
            st = ifcopenshell.api.run(
                "root.create_entity", ifc, ifc_class="IfcBuildingStorey", name=level_id
            )
            st.Elevation = 0.0
            ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=building, products=[st])
            storeys[level_id] = st
        return storeys[level_id]

    exported_counts: dict[str, int] = {}

    for el in model.elements:
        ifc_cls = CATEGORY_TO_IFC.get(el.category, "IfcBuildingElementProxy")
        entity = ifcopenshell.api.run("root.create_entity", ifc, ifc_class=ifc_cls, name=el.id)
        ifcopenshell.api.run(
            "spatial.assign_container",
            ifc,
            relating_structure=_get_storey(el.level),
            products=[entity],
        )

        # Tessellate exact OpenCASCADE B-Rep solid in meters -> IfcTriangulatedFaceSet
        verts, tris = el.shape.tessellate(tolerance)
        v_list = [(float(v.X), float(v.Y), float(v.Z)) for v in verts]
        f_list = [(int(t[0]), int(t[1]), int(t[2])) for t in tris]

        rep = ifcopenshell.api.run(
            "geometry.add_mesh_representation",
            ifc,
            context=body_ctx,
            vertices=[v_list],
            faces=[f_list],
            unit_scale=1.0,
        )
        ifcopenshell.api.run("geometry.assign_representation", ifc, product=entity, representation=rep)
        exported_counts[ifc_cls] = exported_counts.get(ifc_cls, 0) + 1

    ifc.write(str(out_path))
    return {
        "status": "ok",
        "out_path": str(out_path),
        "schema": "IFC4",
        "units": "METERS",
        "storey_count": len(storeys),
        "entity_counts": exported_counts,
        "total_entities": sum(exported_counts.values()),
    }
