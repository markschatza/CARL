"""Convert RocketSim Hoops .cmf collision meshes into CARL's OBJ arena format.

Preserves exact per-mesh grouping (`o mesh_0` .. `o mesh_11`) so CARL builds
per-mesh internal edge info and 4-point contact manifolds matching RocketSim,
plus synthetic flat plane quads (`o plane`) for wheel suspension raycasts.
"""

import argparse
import re
import struct
from pathlib import Path

import numpy as np

BT_TO_UU = 50.0
HOOPS_SIDE_X = 8900.0 / 3.0  # 2966.6666667 UU (exact RocketSim Hoops sidewall)
HOOPS_BACK_Y = 3581.0
HOOPS_CEIL_Z = 1820.0


def load_cmf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated CMF file: {path}")
    num_tris, num_verts = struct.unpack_from("<II", data, 0)
    expected = 8 + num_tris * 12 + num_verts * 12
    if len(data) != expected:
        raise ValueError(
            f"CMF size mismatch for {path}: got {len(data)}, expected {expected}"
        )
    tris = np.frombuffer(data, dtype="<i4", count=num_tris * 3, offset=8).reshape(-1, 3)
    verts = np.frombuffer(
        data, dtype="<f4", count=num_verts * 3, offset=8 + num_tris * 12
    ).reshape(-1, 3)
    return verts.astype(np.float64) * BT_TO_UU, tris


def mesh_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (int(match.group(1)) if match else 10**9, path.name)


def format_vertex_swapped(x: float, y: float, z: float) -> str:
    # CARL's ObjLoader swaps the first two OBJ coordinates (reads y, x, z).
    return f"v {y:.9g} {x:.9g} {z:.9g}"


def convert(cmf_dir: Path, output_obj: Path) -> None:
    cmf_files = sorted(cmf_dir.glob("*.cmf"), key=mesh_sort_key)
    if not cmf_files:
        raise FileNotFoundError(f"No .cmf files found in {cmf_dir}")

    lines: list[str] = [
        "# RocketSim Hoops (Dunk House) collision mesh converted for CARL",
    ]
    vert_offset = 1  # OBJ is 1-indexed
    total_tris = 0
    total_verts = 0

    for mesh_idx, cmf_path in enumerate(cmf_files):
        verts_uu, tris = load_cmf(cmf_path)
        lines.append(f"o mesh_{mesh_idx}")
        for vx, vy, vz in verts_uu:
            lines.append(format_vertex_swapped(float(vx), float(vy), float(vz)))
        for i0, i1, i2 in tris:
            lines.append(
                f"f {int(i0) + vert_offset} {int(i1) + vert_offset} {int(i2) + vert_offset}"
            )
        vert_offset += len(verts_uu)
        total_verts += len(verts_uu)
        total_tris += len(tris)

    # Synthetic flat arena plane quads for wheel suspension raycasts.
    # Tagged `o plane` (nativeMesh = -1) so ball and car-body solves use
    # exact analytic planes while wheel raycasts hit the flat surfaces.
    sx = HOOPS_SIDE_X
    sy = HOOPS_BACK_Y
    sz = HOOPS_CEIL_Z
    plane_quads = [
        # Floor (z = 0, normal +Z)
        ("Floor", [(-sx, -sy, 0.0), (sx, -sy, 0.0), (sx, sy, 0.0), (-sx, sy, 0.0)]),
        # Ceiling (z = 1820, normal -Z)
        ("Ceiling", [(-sx, -sy, sz), (-sx, sy, sz), (sx, sy, sz), (sx, -sy, sz)]),
        # +X wall (x = +2966.6667, normal -X)
        ("+X wall", [(sx, -sy, 0.0), (sx, -sy, sz), (sx, sy, sz), (sx, sy, 0.0)]),
        # -X wall (x = -2966.6667, normal +X)
        ("-X wall", [(-sx, -sy, 0.0), (-sx, sy, 0.0), (-sx, sy, sz), (-sx, -sy, sz)]),
        # +Y wall (y = +3581, normal -Y)
        ("+Y wall", [(-sx, sy, 0.0), (sx, sy, 0.0), (sx, sy, sz), (-sx, sy, sz)]),
        # -Y wall (y = -3581, normal +Y)
        ("-Y wall", [(-sx, -sy, 0.0), (-sx, -sy, sz), (sx, -sy, sz), (sx, -sy, 0.0)]),
    ]

    lines.append("o plane")
    for label, quad in plane_quads:
        lines.append(f"# {label} triangles")
        base = vert_offset
        for vx, vy, vz in quad:
            lines.append(format_vertex_swapped(vx, vy, vz))
        lines.append(f"f {base} {base + 1} {base + 2}")
        lines.append(f"f {base} {base + 2} {base + 3}")
        vert_offset += 4
        total_verts += 4
        total_tris += 2

    output_obj.parent.mkdir(parents=True, exist_ok=True)
    output_obj.write_text("\n".join(lines) + "\n")
    print(
        f"Converted {len(cmf_files)} CMF meshes + 6 plane quads -> {output_obj} "
        f"({total_verts} verts, {total_tris} tris)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmf_dir",
        type=Path,
        help="Directory containing RocketSim hoops/*.cmf files",
    )
    parser.add_argument(
        "output_obj",
        type=Path,
        help="Output OBJ path (e.g. assets/hoops_arena.obj)",
    )
    args = parser.parse_args()
    convert(args.cmf_dir, args.output_obj)


if __name__ == "__main__":
    main()
