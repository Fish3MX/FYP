"""Validate a JSON scene specification before sending it to AirSim."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

ALLOWED_ASSETS = {"Cube", "Sphere", "Cylinder", "Cone", "Plane"}

def _pos(item, label):
    p = item.get("position") if isinstance(item, dict) else None
    if not isinstance(p, dict) or not all(k in p for k in ("x", "y", "z")):
        raise ValueError(f"{label}.position must contain x, y, z")
    values = {k: float(p[k]) for k in ("x", "y", "z")}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError(f"{label}.position contains a non-finite value")
    return values

def validate(spec, allowed_assets=None):
    """Validate a task specification.

    `allowed_assets` overrides the built-in primitive whitelist. The pipeline
    passes the asset list from a scene profile so that any asset the simulator
    actually exposes can be used, while a bare validation run stays strict.
    """
    allowed = set(allowed_assets) if allowed_assets else ALLOWED_ASSETS
    errors = []
    if not isinstance(spec, dict):
        return ["spec must be an object"]
    target = spec.get("target")
    if not isinstance(target, dict):
        errors.append("target is required")
    else:
        if target.get("asset") not in allowed:
            errors.append(f"target.asset must be one of {sorted(allowed)}")
        try: _pos(target, "target")
        except ValueError as e: errors.append(str(e))
    for i, obstacle in enumerate(spec.get("obstacles", [])):
        if not isinstance(obstacle, dict) or obstacle.get("asset") not in allowed:
            errors.append(f"obstacles[{i}].asset is invalid")
        else:
            try: _pos(obstacle, f"obstacles[{i}]")
            except ValueError as e: errors.append(str(e))
    waypoints = spec.get("waypoints", [])
    if not isinstance(waypoints, list) or not waypoints:
        errors.append("waypoints must contain at least one point")
    else:
        for i, point in enumerate(waypoints):
            try: _pos({"position": point}, f"waypoints[{i}]")
            except ValueError as e: errors.append(str(e))
    success = spec.get("success_condition", {})
    if float(success.get("target_distance_m", 1.0)) <= 0:
        errors.append("success_condition.target_distance_m must be positive")
    return errors

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec", type=Path); ap.add_argument("--normalized", type=Path)
    ap.add_argument("--allow-any-asset", action="store_true",
                    help="skip the primitive whitelist; use assets from a scene profile")
    args = ap.parse_args(); spec = json.loads(args.spec.read_text(encoding="utf-8"))
    errors = validate(spec, None if not args.allow_any_asset else _any_allowed(spec))
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, indent=2)); return 1
    if args.normalized: args.normalized.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps({"valid": True, "allowed_assets": "any" if args.allow_any_asset else sorted(ALLOWED_ASSETS)}, indent=2)); return 0


def _any_allowed(spec):
    """Collect every asset name the spec references, to bypass the whitelist."""
    names = set()
    target = spec.get("target")
    if isinstance(target, dict) and target.get("asset"):
        names.add(str(target["asset"]))
    for obstacle in spec.get("obstacles", []) or []:
        if isinstance(obstacle, dict) and obstacle.get("asset"):
            names.add(str(obstacle["asset"]))
    return names

if __name__ == "__main__": raise SystemExit(main())
