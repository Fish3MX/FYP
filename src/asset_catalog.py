#!/usr/bin/env python3
"""Semantic asset catalogue for the OpenUAV / ModernCityMap scene.

This vocabulary is built **only** from the 559 assets that `simListAssets()`
reports for `ModernCityMap` (recorded in
`runs/onboard/profile_openuav_moderncity.json`). Nothing from other maps is
referenced here, so a specification compiled against this file can actually be
instantiated on this scene.

Why a catalogue at all
----------------------
Passing 559 raw names to a language model produces misspellings and invented
assets. Collapsing them into semantic categories gives the model a small,
meaningful vocabulary, and gives the program a place to record physics defaults
and approximate sizes for layout reasoning.

Units
-----
Lengths are metres. `Cube`, `Sphere`, `Cylinder`, `Cone`, `Plane` and the
`Shape_*` family are roughly 1 m across at scale 1, so their scale acts like a
size in metres. Every other asset keeps its modelled size and scale multiplies
it; those sizes are approximations to be measured, not exact values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class AssetCategory:
    """A semantic category and the concrete assets that can stand in for it."""

    name: str
    assets: Sequence[str]
    role: str = "prop"          # structure / prop / target / hazard
    physics: bool = False       # collides by default
    unit_size_m: str = "n/a"    # approximate size, for layout reasoning
    note: str = ""              # what the category is for

    def to_prompt_line(self) -> str:
        assets = ", ".join(self.assets)
        bits = [f"`{self.name}`", f"role={self.role}"]
        if self.physics:
            bits.append("physics=true")
        if self.unit_size_m != "n/a":
            bits.append(f"size~{self.unit_size_m}")
        line = f"- {' | '.join(bits)}\n    assets: {assets}"
        if self.note:
            line += f"\n    usage: {self.note}"
        return line


# --------------------------------------------------------------------------- #
# The catalogue
# --------------------------------------------------------------------------- #
CATALOG: Dict[str, AssetCategory] = {
    # ======== primitives: unit meshes, exact dimensions, always available ====
    "primitive_box": AssetCategory(
        name="primitive_box",
        assets=["Cube", "Shape_Cube"],
        role="structure",
        physics=True,
        unit_size_m="1 m cube, stretched by scale",
        note="First choice for walls, floors and obstacles. scale=[length,width,height] in metres.",
    ),
    "primitive_plane": AssetCategory(
        name="primitive_plane",
        assets=["Plane", "Shape_Plane", "S_1_Unit_Plane"],
        role="structure",
        physics=True,
        unit_size_m="1 m square, zero thickness",
        note="Ground or flat surfaces. Give it a small z scale so it has a collider.",
    ),
    "primitive_sphere": AssetCategory(
        name="primitive_sphere",
        assets=["Sphere", "Shape_Sphere"],
        role="prop",
        physics=True,
        unit_size_m="1 m diameter",
        note="Round obstacles, boulders, debris.",
    ),
    "primitive_cylinder": AssetCategory(
        name="primitive_cylinder",
        assets=["Cylinder", "Shape_Cylinder"],
        role="prop",
        physics=True,
        unit_size_m="1 m diameter, 1 m tall",
        note="Pipes, drums, columns when the real asset is unavailable.",
    ),
    "primitive_cone": AssetCategory(
        name="primitive_cone",
        assets=["Cone", "Shape_Cone"],
        role="prop",
        physics=False,
        unit_size_m="1 m base, 1 m tall",
        note="Cones and markers; also a rough person or debris stand-in.",
    ),
    "primitive_capsule": AssetCategory(
        name="primitive_capsule",
        assets=["Shape_NarrowCapsule", "Shape_WideCapsule"],
        role="target",
        physics=False,
        unit_size_m="~1 m tall",
        note="Best primitive stand-in for a person when a real character is not needed.",
    ),
    "primitive_wedge": AssetCategory(
        name="primitive_wedge",
        assets=["Shape_Wedge_A", "Shape_Wedge_B"],
        role="structure",
        physics=True,
        unit_size_m="1 m wedge",
        note="Ramps and sloped rubble.",
    ),
    "primitive_pipe": AssetCategory(
        name="primitive_pipe",
        assets=["Shape_Pipe", "Shape_Pipe_90", "Shape_Pipe_180", "Shape_Tube", "Shape_Torus"],
        role="prop",
        physics=False,
        unit_size_m="~1 m segment",
        note="Rails, ducts, handrails; decorative unless given physics.",
    ),
    "primitive_trim": AssetCategory(
        name="primitive_trim",
        assets=["Shape_Trim", "Shape_Trim_90_In", "Shape_Trim_90_Out",
                "Shape_QuadPyramid", "Shape_TriPyramid"],
        role="prop",
        physics=False,
        unit_size_m="~1 m trim",
        note="Edges and corners; visual detail only.",
    ),

    # ======== architecture: the modular set that ships with this map ========
    "building": AssetCategory(
        name="building",
        assets=["BP_MBuilding01", "BP_MBuilding02", "BP_MBuilding03",
                "BP_MBuilding04", "BP_MBuilding05"],
        role="structure",
        physics=True,
        unit_size_m="whole building, ~15-30 m tall",
        note="One call places a complete building. Prefer this over stacking parts.",
    ),
    "building_module": AssetCategory(
        name="building_module",
        assets=["SM_MBuilding01_Facade_A", "SM_MBuilding01_Corner_A",
                "SM_MBuilding01_FirstFloor_A", "SM_MBuilding01_Wall",
                "SM_MBuilding02_Facade_A", "SM_MBuilding02_Column_A",
                "SM_MBuilding03_Facade_A", "SM_MBuilding04_Stairs",
                "SM_MBuilding05_Facade_A"],
        role="structure",
        physics=True,
        unit_size_m="one storey piece, ~5-10 m",
        note="Modular parts for hand-assembled buildings when a whole blueprint will not fit.",
    ),
    "wall": AssetCategory(
        name="wall",
        assets=["Wall_400x200", "Wall_400x300", "Wall_400x400", "Wall_500x500",
                "SM_StreetWall01", "SM_StreetWall01_02"],
        role="structure",
        physics=True,
        unit_size_m="4 m long, 2-5 m tall, thin",
        note="Interior and exterior walls. The 400x400 variant is 4 m by 4 m.",
    ),
    "wall_door": AssetCategory(
        name="wall_door",
        assets=["Wall_Door_400x300", "Wall_Door_400x400", "SM_Door", "SM_DoorFrame"],
        role="structure",
        physics=True,
        unit_size_m="4 m wall with a door opening",
        note="Use for doorways so the drone can pass without a separate hole.",
    ),
    "wall_window": AssetCategory(
        name="wall_window",
        assets=["Wall_Window_400x300", "Wall_Window_400x400",
                "SM_GlassWindow", "SM_WindowFrame"],
        role="structure",
        physics=True,
        unit_size_m="4 m wall with a window",
        note="Windows for observation; glass is solid for the drone.",
    ),
    "ground_panel": AssetCategory(
        name="ground_panel",
        assets=["Floor_400x400", "SM_Ground_Floor_Base", "SM_Template_Map_Floor",
                "SM_GroundModule01", "SM_GroundModule02"],
        role="structure",
        physics=True,
        unit_size_m="4 m square panel",
        note="Every generated scene needs an explicit floor, otherwise objects float.",
    ),
    "ceiling": AssetCategory(
        name="ceiling",
        assets=["SM_MBuilding04_Ceiling", "SM_MMetro_Ceiling250x250_",
                "SM_MMetro_Ceiling500x500_"],
        role="structure",
        physics=True,
        unit_size_m="2.5-5 m panel",
        note="Upper floor or roof slab; also closes a room from above.",
    ),
    "roof": AssetCategory(
        name="roof",
        assets=["SM_Roof", "SM_MBuilding01_Roof", "SM_MBuilding05_Roof"],
        role="structure",
        physics=True,
        unit_size_m="roof slab",
        note="Roof pieces; the size varies a lot, prefer primitive_box for exact spans.",
    ),
    "stairs": AssetCategory(
        name="stairs",
        assets=["SM_Stairs", "SM_MMetro_Stairs", "SM_MBuilding04_Stairs"],
        role="structure",
        physics=True,
        unit_size_m="one flight, ~2 m wide",
        note="Between floors. If the size is uncertain, stack primitive_box steps.",
    ),
    "pillar": AssetCategory(
        name="pillar",
        assets=["Pillar_50x500", "SM_PillarFrame", "SM_PillarFrame300",
                "SM_MMetro_Column_A", "SM_MMetro_Column_B"],
        role="structure",
        physics=True,
        unit_size_m="0.5 m wide, 5 m tall",
        note="Support columns and shafts.",
    ),
    "railing": AssetCategory(
        name="railing",
        assets=["SM_MBuilding02_Railing", "SM_MBuilding04_StairRailing_A",
                "SM_MBuilding04_StairRailing_B", "SM_MQueueBarrier"],
        role="prop",
        physics=False,
        unit_size_m="~2 m section",
        note="Handrails and queue barriers; rarely worth giving physics.",
    ),

    # ======== hazards and targets ==========================================
    "person": AssetCategory(
        name="person",
        assets=["SM_Man01", "SM_Man02", "SM_Man10", "SM_Man17", "SM_Man32",
                "SM_Woman04", "SM_Woman27", "SM_Woman44", "SM_Couple02", "SM_Couple04"],
        role="target",
        physics=False,
        unit_size_m="0.6 x 0.6 x 1.8 m",
        note="Standing people. Good search-and-rescue target.",
    ),
    "hazard_fire": AssetCategory(
        name="hazard_fire",
        assets=["Blueprint_Effect_Fire", "Blueprint_Effect_Smoke",
                "Blueprint_Effect_Explosion", "SM_MExtinguisherFire"],
        role="hazard",
        physics=False,
        unit_size_m="~2 m plume, no collider",
        note="Visual fire and smoke only. Never rely on it as an obstacle.",
    ),
    "hazard_scene": AssetCategory(
        name="hazard_scene",
        assets=["AASM_WarningAccident", "AASM_WarningConstruction",
                "SM_MWetFloorSign", "SM_MMetro_Sign_A"],
        role="hazard",
        physics=False,
        unit_size_m="~1 m sign",
        note="Accident and construction markers to give a scene context.",
    ),

    # ======== street furniture and obstacles ===============================
    "road_barrier": AssetCategory(
        name="road_barrier",
        assets=["SM_Barrier01", "SM_Barrier02", "SM_Barrier05", "SM_Barrier09",
                "SM_Barrier12", "SM_Barrier16", "SM_Barricade01",
                "AASM_StreetBarrier", "AASM_TrafficCones_01"],
        role="structure",
        physics=True,
        unit_size_m="1-2 m along the ground",
        note="Road blocks and cones; the usual low obstacles.",
    ),
    "car": AssetCategory(
        name="car",
        assets=["AASM_TeslaM3_parked", "AASM_Cybertruck", "AASM_FiretruckParked",
                "AASM_AmbulanceParked", "AASM_Truck"],
        role="prop",
        physics=True,
        unit_size_m="2 x 4.5 x 1.6 m",
        note="Parked vehicles; also usable as a rescue target.",
    ),
    "bicycle": AssetCategory(
        name="bicycle",
        assets=["AASM_RoadBike", "AASM_Vespa", "AASM_Harley", "AASM_Yamaha"],
        role="prop",
        physics=True,
        unit_size_m="0.6 x 1.8 x 1.1 m",
        note="Bikes and scooters.",
    ),
    "cart": AssetCategory(
        name="cart",
        assets=["AASM_ShoppingTrolley", "AASM_TravelCase", "AASM_ShoppingBag"],
        role="prop",
        physics=True,
        unit_size_m="1 m class",
        note="Small movable clutter.",
    ),
    "crate": AssetCategory(
        name="crate",
        assets=["SM_Shelf", "SM_CornerFrame", "SM_AssetPlatform",
                "SM_MFurniture_A", "SM_MFurniture_B"],
        role="prop",
        physics=True,
        unit_size_m="1-2 m boxy prop",
        note="Boxy clutter; furniture works as a crate stand-in.",
    ),
    "rubble": AssetCategory(
        name="rubble",
        assets=["SM_Rock", "SM_Garbages_Mesh04", "SM_Garbages_Mesh05",
                "SM_cityBarrels_01", "SM_cityBarrels_02"],
        role="prop",
        physics=True,
        unit_size_m="1-2 m",
        note="Debris and barrels; use several for collapsed structure.",
    ),
    "street_prop": AssetCategory(
        name="street_prop",
        assets=["SM_Bench01", "SM_Bench02", "SM_Bin_001", "SM_PhoneBox01",
                "SM_ShopSign01", "AASM_MailBox", "SM_MTrashCan"],
        role="prop",
        physics=True,
        unit_size_m="~1 m",
        note="Benches, bins, signs. Street dressing that can block a low path.",
    ),
    "statue": AssetCategory(
        name="statue",
        assets=["SM_Statue", "SM_MCObelisk01", "SM_MCObelisk02", "SM_MCObelisk03"],
        role="prop",
        physics=True,
        unit_size_m="1.2 x 1.2 x 2 m",
        note="Monuments; good large landmarks.",
    ),

    # ======== vegetation and light =========================================
    "tree": AssetCategory(
        name="tree",
        assets=["SM_Tree1", "SM_Tree2", "SM_Tree3"],
        role="structure",
        physics=True,
        unit_size_m="3 x 3 x 8 m",
        note="Tall obstacles; the canopy is a real collision hazard for a drone.",
    ),
    "bush": AssetCategory(
        name="bush",
        assets=["SM_Bush", "SM_Bush_1", "SM_Bush_2"],
        role="prop",
        physics=True,
        unit_size_m="2 x 2 x 1.5 m",
        note="Low vegetation.",
    ),
    "grass": AssetCategory(
        name="grass",
        assets=["SM_Grass", "SM_Grass_Flowers", "SM_Grass_Flowers1"],
        role="prop",
        physics=False,
        unit_size_m="patches, flat",
        note="Ground cover, no collider.",
    ),
    "street_light": AssetCategory(
        name="street_light",
        assets=["SM_Lamp_001", "SM_Lamp_002", "SM_Traffic_Lamp_001",
                "SM_Traffic_Lamp_002", "SM_Lamp_Wall"],
        role="structure",
        physics=True,
        unit_size_m="0.6 x 0.6 x 8 m",
        note="Poles are thin but solid.",
    ),
    "light_marker": AssetCategory(
        name="light_marker",
        assets=["PointLightBP", "SpotLightBP", "SM_MLampPoint_A",
                "Blueprint_CeilingLight"],
        role="prop",
        physics=False,
        unit_size_m="no collider",
        note="Lighting for visibility inside a scene. Never an obstacle.",
    ),
}


# --------------------------------------------------------------------------- #
# Queries used by the compiler and the verifier
# --------------------------------------------------------------------------- #
def category_names() -> List[str]:
    return list(CATALOG.keys())


def get(name: str) -> AssetCategory:
    if name not in CATALOG:
        raise KeyError(f"unknown asset category '{name}'. Available: {sorted(CATALOG)}")
    return CATALOG[name]


def all_assets() -> List[str]:
    """Every concrete asset name in the catalogue, de-duplicated, order kept."""
    seen: Dict[str, None] = {}
    for category in CATALOG.values():
        for asset in category.assets:
            seen.setdefault(asset, None)
    return list(seen.keys())


def whitelist() -> frozenset:
    """The set of asset names allowed in a specification."""
    return frozenset(all_assets())


def asset_role(asset: str) -> Optional[str]:
    for category in CATALOG.values():
        if asset in category.assets:
            return category.role
    return None


def asset_default_physics(asset: str) -> bool:
    for category in CATALOG.values():
        if asset in category.assets:
            return category.physics
    return False


def categories_for_role(role: str) -> List[str]:
    return [c.name for c in CATALOG.values() if c.role == role]


def prompt_text(include_usage: bool = True) -> str:
    """Render the catalogue for a language model prompt."""
    lines = ["Available asset categories (use ONLY these names):"]
    for category in CATALOG.values():
        if not include_usage:
            lines.append(
                f"- `{category.name}` (role={category.role}"
                f"{', physics=true' if category.physics else ''}"
                f"{f', size~{category.unit_size_m}' if category.unit_size_m != 'n/a' else ''})"
                f" -> {', '.join(category.assets)}"
            )
        else:
            lines.append(category.to_prompt_line())
    return "\n".join(lines)


def compact_table() -> str:
    """One line per category, for eyeballing in a terminal."""
    rows = []
    for category in CATALOG.values():
        rows.append(
            f"{category.name:<18} role={category.role:<10} "
            f"physics={str(category.physics):<5} "
            f"n={len(category.assets):<3} {category.unit_size_m}"
        )
    return "\n".join(rows)


def validate_against(available: Sequence[str]) -> Dict[str, List[str]]:
    """Report catalogue assets that the live scene does not expose.

    Used when a scene profile is at hand: an asset listed here but missing there
    means the vocabulary was written for a different scene.
    """
    have = set(available)
    missing = {category.name: [a for a in category.assets if a not in have]
               for category in CATALOG.values()}
    return {name: names for name, names in missing.items() if names}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect the asset catalogue")
    parser.add_argument("--prompt", action="store_true", help="print the model prompt text")
    parser.add_argument("--assets", action="store_true", help="print the flat asset list")
    parser.add_argument("--check", nargs="*", metavar="ASSET",
                        help="check whether assets are in the catalogue")
    args = parser.parse_args()

    if args.prompt:
        print(prompt_text())
    elif args.assets:
        for name in all_assets():
            print(name)
    elif args.check is not None:
        allowed = whitelist()
        for name in args.check:
            print(f"{'OK   ' if name in allowed else 'MISS '} {name}")
    else:
        print(f"{len(CATALOG)} categories, {len(all_assets())} assets\n")
        print(compact_table())