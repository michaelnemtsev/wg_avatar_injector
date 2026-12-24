"""Turns the meshes and materials of a loaded avatar into something a renderer can draw.

Skinned meshes are posed with the bone transforms stored in the file (the rest
pose the avatar was exported in), so the model is assembled the way VSeeFace
shows it before tracking moves anything.

Coordinates are converted from Unity's left-handed space to OpenGL's
right-handed one by negating X. The model keeps facing +Z.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from UnityPy.helpers.MeshHelper import MeshHandler

from vsf_bundle import AvatarBundle, TexKey, _pairs, shader_name

MAIN_TEXTURE_SLOTS = ("_MainTex", "_BaseMap", "_BaseColorMap", "_BaseTex", "_MainTexture",
                      "_AlbedoMap", "_Albedo", "_DiffuseMap", "_Diffuse")
MAIN_COLOUR_SLOTS = ("_Color", "_BaseColor", "_MainColor", "_TintColor")
EMISSION_TEXTURE_SLOTS = ("_EmissionMap", "_EmissiveMap", "_EmissionTex")
EMISSION_COLOUR_SLOTS = ("_EmissionColor", "_EmissiveColor")
NOT_A_COLOUR_MAP = re.compile(
    r"bump|normal|emissi|mask|matcap|sphere|rim|shade|shading|shadow|outline|occlusion|"
    r"metallic|gloss|spec|parallax|height|detail|ramp|noise|lut|dissolve",
    re.IGNORECASE,
)


@dataclass
class SceneMaterial:
    name: str
    shader: str = ""
    main_tex: Optional[TexKey] = None
    main_st: Tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)
    colour: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    emission_tex: Optional[TexKey] = None
    emission_st: Tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)
    emission_colour: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mode: str = "opaque"  # "opaque" | "cutout" | "transparent"
    cutoff: float = 0.5


@dataclass
class DrawBatch:
    material: int
    vertices: np.ndarray  # (n, 8) float32: position, normal, uv, already expanded per triangle corner
    renderer: str = ""


@dataclass
class Scene:
    materials: List[SceneMaterial] = field(default_factory=list)
    batches: List[DrawBatch] = field(default_factory=list)
    bounds_min: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    bounds_max: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))
    head: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)

    def texture_keys(self) -> List[TexKey]:
        keys: List[TexKey] = []
        for material in self.materials:
            for key in (material.main_tex, material.emission_tex):
                if key is not None and key not in keys:
                    keys.append(key)
        return keys

    @property
    def triangle_count(self) -> int:
        return sum(len(batch.vertices) for batch in self.batches) // 3


def _trs(position, rotation, scale) -> np.ndarray:
    x, y, z, w = rotation
    norm = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    matrix = np.identity(4)
    matrix[0, :3] = (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w))
    matrix[1, :3] = (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w))
    matrix[2, :3] = (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))
    matrix[:3, :3] *= np.array(scale)[None, :]
    matrix[:3, 3] = position
    return matrix


def _matrix(m) -> np.ndarray:
    return np.array([[getattr(m, f"e{row}{col}") for col in range(4)] for row in range(4)], dtype=np.float64)


class _Hierarchy:
    """Transform tree of the bundle with cached world matrices and active state."""

    def __init__(self, objects):
        self.local: Dict[TexKey, np.ndarray] = {}
        self.parent: Dict[TexKey, Optional[TexKey]] = {}
        self.transform_of_object: Dict[TexKey, TexKey] = {}
        self.object_of_transform: Dict[TexKey, TexKey] = {}
        self.object_name: Dict[TexKey, str] = {}
        self.object_active: Dict[TexKey, bool] = {}
        self._world: Dict[TexKey, np.ndarray] = {}

        for obj in objects:
            file_name = obj.assets_file.name
            type_name = obj.type.name
            try:
                if type_name in ("Transform", "RectTransform"):
                    t = obj.read()
                    key = (file_name, obj.path_id)
                    p, r, s = t.m_LocalPosition, t.m_LocalRotation, t.m_LocalScale
                    self.local[key] = _trs((p.x, p.y, p.z), (r.x, r.y, r.z, r.w), (s.x, s.y, s.z))
                    father = t.m_Father
                    self.parent[key] = (file_name, father.m_PathID) if father.m_PathID else None
                    owner = (file_name, t.m_GameObject.m_PathID)
                    self.transform_of_object[owner] = key
                    self.object_of_transform[key] = owner
                elif type_name == "GameObject":
                    g = obj.read()
                    key = (file_name, obj.path_id)
                    self.object_name[key] = g.m_Name
                    self.object_active[key] = bool(getattr(g, "m_IsActive", True))
            except Exception:
                continue

    def world(self, key: Optional[TexKey]) -> np.ndarray:
        if key is None or key not in self.local:
            return np.identity(4)
        cached = self._world.get(key)
        if cached is not None:
            return cached
        chain = []
        cursor: Optional[TexKey] = key
        while cursor is not None and cursor in self.local and cursor not in self._world and len(chain) < 512:
            chain.append(cursor)
            cursor = self.parent.get(cursor)
        matrix = self._world.get(cursor, np.identity(4)) if cursor is not None else np.identity(4)
        for item in reversed(chain):
            matrix = matrix @ self.local[item]
            self._world[item] = matrix
        return self._world[key]

    def active(self, object_key: TexKey) -> bool:
        cursor = self.transform_of_object.get(object_key)
        if cursor is None:
            return self.object_active.get(object_key, True)
        steps = 0
        while cursor is not None and steps < 512:
            owner = self.object_of_transform.get(cursor)
            if owner is not None and not self.object_active.get(owner, True):
                return False
            cursor = self.parent.get(cursor)
            steps += 1
        return True


def _material_from(material, file_name: str, bundle: AvatarBundle) -> SceneMaterial:
    result = SceneMaterial(name=getattr(material, "m_Name", "") or "material", shader=shader_name(material))
    saved = material.m_SavedProperties
    textures: Dict[str, Tuple[TexKey, Tuple[float, float, float, float]]] = {}
    for slot, tex_env in _pairs(getattr(saved, "m_TexEnvs", None)):
        pptr = getattr(tex_env, "m_Texture", None)
        if not getattr(pptr, "m_PathID", 0) or getattr(pptr, "m_FileID", 0):
            continue
        key = (file_name, pptr.m_PathID)
        if bundle.entry(key) is None:
            continue
        scale, offset = getattr(tex_env, "m_Scale", None), getattr(tex_env, "m_Offset", None)
        st = (getattr(scale, "x", 1.0), getattr(scale, "y", 1.0), getattr(offset, "x", 0.0), getattr(offset, "y", 0.0))
        textures[str(slot)] = (key, st)
    colours = {str(k): v for k, v in _pairs(getattr(saved, "m_Colors", None))}
    floats = {str(k): float(v) for k, v in _pairs(getattr(saved, "m_Floats", None))}

    for slot in MAIN_TEXTURE_SLOTS:
        if slot in textures:
            result.main_tex, result.main_st = textures[slot]
            break
    else:
        for slot, (key, st) in textures.items():
            if not NOT_A_COLOUR_MAP.search(slot):
                result.main_tex, result.main_st = key, st
                break

    for slot in MAIN_COLOUR_SLOTS:
        if slot in colours:
            c = colours[slot]
            result.colour = (c.r, c.g, c.b, c.a)
            break

    keywords = getattr(material, "m_ValidKeywords", None)
    if keywords is None:
        keywords = (getattr(material, "m_ShaderKeywords", "") or "").split()
    keywords = set(keywords)

    emission_colour = (0.0, 0.0, 0.0)
    for slot in EMISSION_COLOUR_SLOTS:
        if slot in colours:
            c = colours[slot]
            emission_colour = (min(c.r, 1.5), min(c.g, 1.5), min(c.b, 1.5))
            break
    # Unity's built-in shaders only emit when the _EMISSION keyword is on; toon shaders
    # (MToon and friends) always add the emission term.
    standard_like = (not result.shader) or "standard" in result.shader.lower() or "universal" in result.shader.lower()
    emits = max(emission_colour) > 0.001 and ("_EMISSION" in keywords or not standard_like)
    if emits:
        result.emission_colour = emission_colour
        for slot in EMISSION_TEXTURE_SLOTS:
            if slot in textures:
                result.emission_tex, result.emission_st = textures[slot]
                break

    tags = {str(k): str(v) for k, v in _pairs(getattr(material, "stringTagMap", None))}
    render_type = tags.get("RenderType", "")
    queue = int(getattr(material, "m_CustomRenderQueue", -1) or -1)
    if render_type == "TransparentCutout" or "_ALPHATEST_ON" in keywords:
        result.mode = "cutout"
    elif render_type == "Transparent" or keywords & {"_ALPHABLEND_ON", "_ALPHAPREMULTIPLY_ON"}:
        result.mode = "transparent"
    elif "_Mode" in floats:  # Standard
        result.mode = ("opaque", "cutout", "transparent", "transparent")[int(floats["_Mode"]) % 4]
    elif "_BlendMode" in floats:  # MToon
        result.mode = ("opaque", "cutout", "transparent", "transparent")[int(floats["_BlendMode"]) % 4]
    elif floats.get("_Surface", 0.0) >= 1.0:  # URP
        result.mode = "transparent"
    elif floats.get("_AlphaClip", 0.0) >= 1.0:
        result.mode = "cutout"
    elif queue >= 3000:
        result.mode = "transparent"
    elif queue >= 2450:
        result.mode = "cutout"
    result.cutoff = floats.get("_Cutoff", 0.5)
    return result


def _flat_normals(positions: np.ndarray) -> np.ndarray:
    tri = positions.reshape(-1, 3, 3)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.repeat(normals, 3, axis=0)


def build_scene(bundle: AvatarBundle) -> Scene:
    scene = Scene()
    objects = list(bundle.env.objects)
    hierarchy = _Hierarchy(objects)

    mesh_of_object: Dict[TexKey, object] = {}
    for obj in objects:
        if obj.type.name == "MeshFilter":
            try:
                mesh_filter = obj.read()
                mesh_of_object[(obj.assets_file.name, mesh_filter.m_GameObject.m_PathID)] = mesh_filter.m_Mesh
            except Exception:
                continue

    material_index: Dict[TexKey, int] = {}
    bone_keys: set = set()

    def material_for(pptr, file_name: str) -> Optional[int]:
        if not getattr(pptr, "m_PathID", 0) or getattr(pptr, "m_FileID", 0):
            return None
        key = (file_name, pptr.m_PathID)
        if key not in material_index:
            try:
                scene.materials.append(_material_from(pptr.read(), file_name, bundle))
            except Exception as exc:
                scene.warnings.append(f"Material could not be read: {exc}")
                scene.materials.append(SceneMaterial(name="unreadable"))
            material_index[key] = len(scene.materials) - 1
        return material_index[key]

    for obj in objects:
        type_name = obj.type.name
        if type_name not in ("SkinnedMeshRenderer", "MeshRenderer"):
            continue
        file_name = obj.assets_file.name
        label = type_name
        try:
            renderer = obj.read()
            owner = (file_name, renderer.m_GameObject.m_PathID)
            label = hierarchy.object_name.get(owner, type_name)
            if not getattr(renderer, "m_Enabled", True) or not hierarchy.active(owner):
                continue

            mesh_pptr = renderer.m_Mesh if type_name == "SkinnedMeshRenderer" else mesh_of_object.get(owner)
            if mesh_pptr is None or not getattr(mesh_pptr, "m_PathID", 0):
                continue
            mesh = mesh_pptr.read()
            handler = MeshHandler(mesh)
            handler.process()
            if not handler.m_Vertices:
                continue

            positions = np.asarray(handler.m_Vertices, dtype=np.float64)[:, :3]
            count = len(positions)
            normals = None
            if handler.m_Normals and len(handler.m_Normals) == count:
                normals = np.asarray(handler.m_Normals, dtype=np.float64)[:, :3]
            uvs = np.zeros((count, 2), dtype=np.float64)
            if handler.m_UV0 and len(handler.m_UV0) == count:
                uvs = np.asarray(handler.m_UV0, dtype=np.float64)[:, :2]

            own_world = hierarchy.world(hierarchy.transform_of_object.get(owner))
            bones = list(getattr(renderer, "m_Bones", None) or []) if type_name == "SkinnedMeshRenderer" else []
            bind_poses = list(getattr(mesh, "m_BindPose", None) or [])
            skinned = (
                bones and bind_poses
                and handler.m_BoneIndices and handler.m_BoneWeights
                and len(handler.m_BoneIndices) == count and len(handler.m_BoneWeights) == count
            )

            homogeneous = np.concatenate([positions, np.ones((count, 1))], axis=1)
            if skinned:
                palette = np.empty((len(bones), 4, 4))
                for index, bone in enumerate(bones):
                    bone_key = (file_name, bone.m_PathID) if getattr(bone, "m_PathID", 0) else None
                    if bone_key is not None:
                        bone_keys.add(bone_key)
                    bind = _matrix(bind_poses[index]) if index < len(bind_poses) else np.identity(4)
                    palette[index] = (hierarchy.world(bone_key) if bone_key else own_world) @ bind
                indices = np.clip(np.asarray(handler.m_BoneIndices, dtype=np.int64), 0, len(bones) - 1)
                weights = np.asarray(handler.m_BoneWeights, dtype=np.float64)
                influences = min(indices.shape[1], weights.shape[1])
                total = weights[:, :influences].sum(axis=1)
                blended = np.zeros((count, 4, 4))
                for slot in range(influences):
                    blended += weights[:, slot, None, None] * palette[indices[:, slot]]
                unweighted = total < 1e-6
                if unweighted.any():
                    blended[unweighted] = own_world
                    total = np.where(unweighted, 1.0, total)
                blended /= total[:, None, None]
                world_positions = np.einsum("nij,nj->ni", blended, homogeneous)[:, :3]
                if normals is not None:
                    normals = np.einsum("nij,nj->ni", blended[:, :3, :3], normals)
            else:
                world_positions = (homogeneous @ own_world.T)[:, :3]
                if normals is not None:
                    normals = normals @ own_world[:3, :3].T

            # Unity (left-handed) -> OpenGL (right-handed).
            world_positions[:, 0] *= -1.0
            if normals is not None:
                normals[:, 0] *= -1.0

            materials = list(getattr(renderer, "m_Materials", None) or [])
            submeshes = list(getattr(mesh, "m_SubMeshes", None) or [])
            for sub_index, triangles in enumerate(handler.get_triangles()):
                if sub_index >= len(materials) or not triangles:
                    continue
                material_id = material_for(materials[sub_index], file_name)
                if material_id is None:
                    continue
                index_array = np.asarray(triangles, dtype=np.int64).reshape(-1)
                base_vertex = int(getattr(submeshes[sub_index], "baseVertex", 0) or 0) if sub_index < len(submeshes) else 0
                index_array = index_array + base_vertex
                index_array = index_array[: len(index_array) // 3 * 3]
                if index_array.size == 0 or index_array.max() >= count or index_array.min() < 0:
                    scene.warnings.append(f"Skipped a submesh of '{label}' with out-of-range indices.")
                    continue
                corner_positions = world_positions[index_array]
                corner_normals = normals[index_array] if normals is not None else _flat_normals(corner_positions)
                lengths = np.linalg.norm(corner_normals, axis=1, keepdims=True)
                corner_normals = corner_normals / np.where(lengths < 1e-9, 1.0, lengths)
                packed = np.concatenate([corner_positions, corner_normals, uvs[index_array]], axis=1)
                scene.batches.append(DrawBatch(material_id, np.ascontiguousarray(packed, dtype=np.float32), label))
        except Exception as exc:
            scene.warnings.append(f"Skipped '{label}': {exc}")

    if not scene.batches:
        raise ValueError("No drawable meshes were found in this avatar.")

    all_positions = np.concatenate([batch.vertices[:, :3] for batch in scene.batches], axis=0)
    finite = all_positions[np.isfinite(all_positions).all(axis=1)]
    scene.bounds_min = finite.min(axis=0)
    scene.bounds_max = finite.max(axis=0)
    scene.head = _find_head(hierarchy, bone_keys, scene)
    return scene


def _find_head(hierarchy: _Hierarchy, bone_keys: set, scene: Scene) -> Optional[np.ndarray]:
    """World position of the head bone, used to frame the portrait thumbnail."""
    best: Optional[Tuple[Tuple[int, int], TexKey]] = None
    candidates = bone_keys or set(hierarchy.local.keys())
    for key in candidates:
        owner = hierarchy.object_of_transform.get(key)
        name = hierarchy.object_name.get(owner, "").strip().lower() if owner else ""
        if "head" not in name or re.search(r"end|top|tip|nub|headset|headphone|forehead", name):
            continue
        tail = re.split(r"[\s_:.\-|]+", name)[-1]
        rank = (0 if name == "head" else 1 if tail == "head" else 2 if name.endswith("head") else 3, len(name))
        if best is None or rank < best[0]:
            best = (rank, key)
    if best is None:
        return None
    position = hierarchy.world(best[1])[:3, 3].copy()
    position[0] *= -1.0
    low, high = scene.bounds_min, scene.bounds_max
    margin = (high - low) * 0.05
    if np.any(position < low - margin) or np.any(position > high + margin):
        return None  # a stray "head" object that is not part of the visible model
    return position.astype(np.float32)
