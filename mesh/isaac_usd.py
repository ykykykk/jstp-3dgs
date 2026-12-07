"""Zero-dependency Pixar OpenUSD (.usda) scene exporter for NVIDIA Isaac Sim (RTX LiDAR + PhysX Static Collision)."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import numpy as np


def _write_vec3_array(fh: io.TextIOBase, arr: np.ndarray, *, decimals: int = 5, chunk: int = 32768) -> None:
    """Stream an [N, 3] float array as valid USD point3f[]/normal3f[]/color3f[] without huge temporary strings."""
    n = int(arr.shape[0])
    if n == 0:
        fh.write("[]")
        return
    fmt = f"(%.{decimals}f, %.{decimals}f, %.{decimals}f)"
    fh.write("[\n")
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        buf = io.BytesIO()
        np.savetxt(buf, arr[s0:s1], fmt=fmt, delimiter="", newline=",\n")
        txt = buf.getvalue().decode("ascii")
        if s1 == n and txt.endswith(",\n"):
            txt = txt[:-2] + "\n"
        fh.write(txt)
    fh.write("    ]")


def _write_int_array(fh: io.TextIOBase, arr: np.ndarray, *, per_line: int = 24, chunk: int = 131072) -> None:
    """Stream a 1D integer array as valid USD int[] without trailing commas."""
    flat = np.asarray(arr, dtype=np.int64).reshape(-1)
    n = int(flat.size)
    if n == 0:
        fh.write("[]")
        return
    fh.write("[\n")
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        sub = flat[s0:s1]
        lines = []
        for l0 in range(0, sub.size, per_line):
            row = sub[l0 : l0 + per_line]
            lines.append(", ".join(map(str, row.tolist())))
        block = ",\n".join(lines)
        if s1 < n:
            fh.write(block + ",\n")
        else:
            fh.write(block + "\n")
    fh.write("    ]")


def write_mesh_usda(
    path: str | Path,
    prim_name: str,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    vertex_normals: np.ndarray | None = None,
    vertex_colors: np.ndarray | None = None,
    up_axis: Literal["Z", "Y"] = "Z",
    meters_per_unit: float = 1.0,
) -> Path:
    """Write a standards-compliant standalone USD ASCII triangle mesh file (.usda) with zero external USD deps."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    n_v = int(verts.shape[0])
    n_f = int(tris.shape[0])

    if n_v > 0:
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
    else:
        bmin = np.zeros(3, dtype=np.float32)
        bmax = np.zeros(3, dtype=np.float32)

    with open(out_p, "w", encoding="ascii", buffering=1024 * 1024) as fh:
        fh.write(
            f'#usda 1.0\n'
            f'(\n'
            f'    defaultPrim = "{prim_name}"\n'
            f'    metersPerUnit = {float(meters_per_unit):.6g}\n'
            f'    upAxis = "{up_axis}"\n'
            f')\n\n'
            f'def Mesh "{prim_name}"\n'
            f'{{\n'
            f'    uniform bool doubleSided = 0\n'
            f'    float3[] extent = [({bmin[0]:.5f}, {bmin[1]:.5f}, {bmin[2]:.5f}), ({bmax[0]:.5f}, {bmax[1]:.5f}, {bmax[2]:.5f})]\n'
            f'    uniform token orientation = "rightHanded"\n'
            f'    uniform token subdivisionScheme = "none"\n'
        )
        fh.write("    int[] faceVertexCounts = ")
        _write_int_array(fh, np.full(n_f, 3, dtype=np.int32), per_line=36)
        fh.write("\n")

        fh.write("    int[] faceVertexIndices = ")
        _write_int_array(fh, tris.reshape(-1), per_line=24)
        fh.write("\n")

        fh.write("    point3f[] points = ")
        _write_vec3_array(fh, verts, decimals=5)
        fh.write("\n")

        if vertex_normals is not None and len(vertex_normals) == n_v and n_v > 0:
            nrm = np.asarray(vertex_normals, dtype=np.float32).reshape(-1, 3)
            fh.write("    normal3f[] normals = ")
            _write_vec3_array(fh, nrm, decimals=4)
            fh.write(' (\n        interpolation = "vertex"\n    )\n')

        if vertex_colors is not None and len(vertex_colors) == n_v and n_v > 0:
            col = np.clip(np.asarray(vertex_colors, dtype=np.float32).reshape(-1, 3), 0.0, 1.0)
            fh.write("    color3f[] primvars:displayColor = ")
            _write_vec3_array(fh, col, decimals=4)
            fh.write(' (\n        interpolation = "vertex"\n    )\n')

        fh.write("}\n")
    return out_p


def export_isaac_usda_scene(
    out_dir: str | Path,
    *,
    lidar_vertices: np.ndarray,
    lidar_triangles: np.ndarray,
    lidar_normals: np.ndarray | None,
    lidar_colors: np.ndarray | None,
    collision_vertices: np.ndarray,
    collision_triangles: np.ndarray,
    collision_normals: np.ndarray | None,
    up_axis: Literal["z", "y", "none"] = "z",
    meters_per_unit: float = 1.0,
    collision_approximation: Literal["none", "sdf", "convexDecomposition"] = "none",
) -> dict[str, str]:
    """Export Isaac Sim ready USD assembly (`scene_isaac.usda`) referencing RTX LiDAR + PhysX Static Collision meshes."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    usd_up: Literal["Z", "Y"] = "Y" if up_axis == "y" else "Z"

    lidar_usda = write_mesh_usda(
        out_p / "mesh_lidar.usda",
        "LiDARMesh",
        lidar_vertices,
        lidar_triangles,
        vertex_normals=lidar_normals,
        vertex_colors=lidar_colors,
        up_axis=usd_up,
        meters_per_unit=meters_per_unit,
    )
    coll_usda = write_mesh_usda(
        out_p / "mesh_collision.usda",
        "PhysXCollisionMesh",
        collision_vertices,
        collision_triangles,
        vertex_normals=collision_normals,
        vertex_colors=None,
        up_axis=usd_up,
        meters_per_unit=meters_per_unit,
    )

    scene_usda = out_p / "scene_isaac.usda"
    approx_tok = str(collision_approximation)
    scene_txt = (
        f'#usda 1.0\n'
        f'(\n'
        f'    defaultPrim = "World"\n'
        f'    doc = "JSTP-3DGS v2.3 Isaac Sim Scene (RTX LiDAR visual/raycast mesh + PhysX static triangle collider)"\n'
        f'    metersPerUnit = {float(meters_per_unit):.6g}\n'
        f'    upAxis = "{usd_up}"\n'
        f')\n\n'
        f'def Xform "World"\n'
        f'{{\n'
        f'    def Xform "Scene"\n'
        f'    {{\n'
        f'        def Mesh "LiDARMesh" (\n'
        f'            doc = "High-detail manifold surface for RTX LiDAR / Radar and visual rendering (no PhysX collider)"\n'
        f'            prepend references = @./{lidar_usda.name}@\n'
        f'        )\n'
        f'        {{\n'
        f'            uniform token purpose = "default"\n'
        f'        }}\n\n'
        f'        def Mesh "PhysXCollisionMesh" (\n'
        f'            doc = "Clean decimated manifold static collider bound with UsdPhysics APIs"\n'
        f'            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n'
        f'            prepend references = @./{coll_usda.name}@\n'
        f'        )\n'
        f'        {{\n'
        f'            uniform token physics:approximation = "{approx_tok}"\n'
        f'            bool physics:collisionEnabled = 1\n'
        f'            uniform token purpose = "guide"\n'
        f'        }}\n'
        f'    }}\n'
        f'}}\n'
    )
    scene_usda.write_text(scene_txt, encoding="ascii")
    return {
        "scene_isaac_usda": str(scene_usda),
        "mesh_lidar_usda": str(lidar_usda),
        "mesh_collision_usda": str(coll_usda),
    }
