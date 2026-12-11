"""Generate a deterministic AVBD stress scene beside a working one_body.s72.

The template should have one dynamic, centered Blender default cube mesh
(local vertex bounds -1 to +1), one static slab, and a root perspective camera.
The generated scene references the same mesh and material files as the template.
"""

import argparse
import json
import math
from pathlib import Path
import random


IDENTITY = [0, 0, 0, 1]


def grid_offset(index, width, step):
    return (index - (width - 1) / 2) * step


def stack_layout(count, edge, height, *, no_gaps=False):
    columns = math.ceil(count / height)
    width = math.ceil(math.sqrt(columns))
    level_spacing = 1.0 if no_gaps else 1.015
    floor_clearance = 0.0 if no_gaps else 0.03
    for index in range(count):
        column, level = divmod(index, height)
        yield (
            grid_offset(column % width, width, 2.5 * edge),
            grid_offset(column // width, width, 2.5 * edge),
            edge * (0.5 + level_spacing * level) + floor_clearance,
        ), IDENTITY


def pile_layout(count, edge, seed):
    rng = random.Random(seed)
    width = math.ceil(count ** (1 / 3))
    for index in range(count):
        layer, cell = divmod(index, width * width)
        yaw = rng.uniform(-math.pi, math.pi) / 2
        pitch = rng.uniform(-0.2, 0.2) / 2
        rotation = [
            math.cos(yaw) * math.sin(pitch),
            math.sin(yaw) * math.sin(pitch),
            math.sin(yaw) * math.cos(pitch),
            math.cos(yaw) * math.cos(pitch),
        ]
        yield (
            grid_offset(cell % width, width, 1.65 * edge) + rng.uniform(-0.05, 0.05) * edge,
            grid_offset(cell // width, width, 1.65 * edge) + rng.uniform(-0.05, 0.05) * edge,
            edge * (0.85 + 1.4 * layer),
        ), rotation


def tower_layout(count, edge):
    width = max(2, math.ceil(math.sqrt(count / 10)))
    for index in range(count):
        layer, cell = divmod(index, width * width)
        # Each successive layer overhangs the one below.
        yield (
            grid_offset(cell % width, width, 1.015 * edge) + 0.85 * edge * layer,
            grid_offset(cell // width, width, 1.015 * edge),
            edge * (0.5 + 1.015 * layer) + 0.03,
        ), IDENTITY


def look_at(eye, target):
    # S72 quaternions are xyzw. Blender cameras and spots look along local -Z.
    dx, dy, dz = (b - a for a, b in zip(eye, target))
    yaw = math.atan2(-dx, dy) / 2
    pitch = math.atan2(math.hypot(dx, dy), -dz) / 2
    return [
        math.cos(yaw) * math.sin(pitch),
        math.sin(yaw) * math.sin(pitch),
        math.sin(yaw) * math.cos(pitch),
        math.cos(yaw) * math.cos(pitch),
    ]


def configure_view(nodes, roots, records, center, radius, shadows):
    camera_defs = {r["name"]: r for r in records if r["type"] == "CAMERA"}
    light_defs = {r["name"]: r for r in records if r["type"] == "LIGHT"}
    camera_found = False
    for name in roots:
        node = nodes[name]
        camera = camera_defs.get(node.get("camera"))
        if camera and "perspective" in camera:
            eye = [center[0] + 1.9 * radius, center[1] - 2.45 * radius,
                   center[2] + 1.5 * radius]
            node["translation"] = eye
            node["rotation"] = look_at(eye, center)
            camera["perspective"].update(vfov=0.83, near=0.1, far=max(100, 8 * radius))
            camera_found = True
        light = light_defs.get(node.get("light"))
        if light and "spot" in light:
            eye = [center[0] + radius, center[1] - 1.25 * radius,
                   center[2] + 2.5 * radius]
            node["translation"] = eye
            node["rotation"] = look_at(eye, center)
            light["spot"]["fov"] = 1.4
            light["spot"]["power"] *= (math.dist(eye, center) / 12) ** 2
    for light in light_defs.values():
        light["shadow"] = shadows
    if not camera_found:
        raise ValueError("Template needs a root node with a perspective camera.")


def build_scene(template, layout, edge, shadows, dynamic_bounds=True, friction=0.0):
    version, *records = template
    if version != "s72-v2":
        raise ValueError("Expected an s72-v2 template.")
    scene, = (r for r in records if r["type"] == "SCENE")
    nodes = {r["name"]: r for r in records if r["type"] == "NODE"}

    dynamic = [n for n in nodes.values() if n.get("rigidBody") and n.get("mass", 1) > 0]
    static = [n for n in nodes.values() if n.get("rigidBody") and n.get("mass", 1) == 0]
    if len(dynamic) != 1 or len(static) != 1:
        raise ValueError("Use the one-body template with one dynamic cube and one static floor.")
    cube, = dynamic
    floor, = static
    if any(n["name"] not in scene["roots"] or n.get("children") for n in (cube, floor)):
        raise ValueError("The cube and floor must be root nodes without children.")

    placements = list(layout)
    xs, ys, zs = zip(*(position for position, _ in placements))
    center = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (max(zs) + edge) / 2]
    floor_half_x = (max(xs) - min(xs)) / 2 + 20 * edge
    floor_half_y = (max(ys) - min(ys)) / 2 + 20 * edge
    floor.update(mesh=cube["mesh"], translation=[center[0], center[1], -0.2],
                 rotation=IDENTITY, scale=[floor_half_x, floor_half_y, 0.2])

    roots = [name for name in scene["roots"] if name != cube["name"]]
    radius = max(floor_half_x, floor_half_y, center[2], 1)
    configure_view(nodes, roots, records, center, radius, shadows)

    bodies = []
    half = edge / 2
    for index, (position, rotation) in enumerate(placements):
        name = f"AVBD_Box_{index:06d}"
        if name in nodes:
            raise ValueError(f"Generated node name conflicts with template: {name}")
        bodies.append({
            "type": "NODE", "name": name, "translation": list(position),
            "rotation": rotation, "scale": [half, half, half],
            "mesh": cube["mesh"], "rigidBody": True, "mass": cube.get("mass", 1.0),
        })
    scene["roots"] = roots + [body["name"] for body in bodies]
    scene["friction"] = friction
    scene["mortonBounds"] = {
        "min": [math.floor(min(xs) - 3 * edge), math.floor(min(ys) - 3 * edge), -2],
        "max": [math.ceil(max(xs) + 3 * edge), math.ceil(max(ys) + 3 * edge),
                math.ceil(max(zs) + 2 * edge)],
        "dynamic": dynamic_bounds,
    }
    # Physics controls the generated poses; omit the template's animation drivers.
    records = [r for r in records if r is not cube and r is not scene and r["type"] != "DRIVER"]
    return [version, *records, *bodies, scene]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("layout", choices=("stacks", "pile", "tower"))
    parser.add_argument("--count", type=int, default=256, help="Number of dynamic cubes.")
    parser.add_argument("--edge", type=float, default=0.75, help="Cube side length.")
    parser.add_argument("--stack-height", type=int, default=8)
    parser.add_argument("--no-gaps", action="store_true",
                        help="Start stacks with touching box faces and the bottom box on the floor.")
    parser.add_argument("--seed", type=int, default=418)
    parser.add_argument("--shadows", type=int, default=1024, help="Shadow-map width, or 0.")
    parser.add_argument("--friction", type=float, help="Coulomb coefficient (default: 0.6 for stacks, else 0).")
    parser.add_argument("--dynamic-bounds", choices=("on", "off"),
                        help="Recompute Morton bounds each step (default: on). "
                             "An explicit choice adds a mode suffix to the output name.")
    args = parser.parse_args()
    if args.count < 1 or args.stack_height < 1 or not math.isfinite(args.edge) or args.edge <= 0:
        parser.error("Count, stack height, and cube edge length must be positive.")
    if args.shadows < 0 or (args.shadows & (args.shadows - 1)):
        parser.error("Shadow-map width must be 0 or a power of two.")
    friction = args.friction if args.friction is not None else (0.6 if args.layout == "stacks" else 0.0)
    if not math.isfinite(friction) or friction < 0:
        parser.error("Friction must be finite and nonnegative.")
    if args.no_gaps and args.layout != "stacks":
        parser.error("--no-gaps requires the stacks layout.")

    if args.layout == "stacks":
        layout = stack_layout(args.count, args.edge, args.stack_height, no_gaps=args.no_gaps)
    elif args.layout == "pile":
        layout = pile_layout(args.count, args.edge, args.seed)
    else:
        layout = tower_layout(args.count, args.edge)

    dynamic_bounds = args.dynamic_bounds != "off"
    suffix = ""
    if args.dynamic_bounds is not None:
        suffix = "_dynamic" if dynamic_bounds else "_fixed"
    if args.friction is not None:
        suffix += f"_mu{friction}".replace(".", "p")
    if args.no_gaps:
        suffix += "_no_gaps"
    output = args.template.with_name(f"avbd_{args.layout}_{args.count}{suffix}.s72")
    try:
        template = json.loads(args.template.read_text(encoding="utf-8-sig"))
        result = build_scene(template, layout, args.edge, args.shadows, dynamic_bounds, friction)
        with output.open("x", encoding="utf-8") as stream:
            # One object per line keeps large generated scenes easy to inspect.
            stream.write("[\n")
            for index, record in enumerate(result):
                if index:
                    stream.write(",\n")
                json.dump(record, stream, separators=(",", ":"), ensure_ascii=True)
            stream.write("\n]\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"{output}  ({args.count} dynamic cubes + 1 floor)")


if __name__ == "__main__":
    main()
