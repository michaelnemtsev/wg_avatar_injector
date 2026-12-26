"""Turns the meshes and materials of a loaded avatar into something a renderer can draw.

Skinned meshes are posed with the bone transforms stored in the file (the rest
pose the avatar was exported in), so the model is assembled the way VSeeFace
shows it before tracking moves anything. The avatar's VRM expressions (blend
shape clips) are read as well and can be switched on and off, which re-poses
the affected meshes.

Coordinates are converted from Unity's left-handed space to OpenGL's
right-handed one by negating X. The model keeps facing +Z.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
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
    mode: str = "opaque"  # "opaque" | "cutout" | "transparent" | "hidden"
    cutoff: float = 0.5
    # What the shader shows when a slot is empty: "white", "black" (transparent), "gray", "bump" or "red".
    main_default: str = "white"
    emission_default: str = "white"
    slots: Dict[str, Optional[TexKey]] = field(default_factory=dict)  # every texture slot, None when empty
    defaults: Dict[str, str] = field(default_factory=dict)  # the shader's default texture per slot
    vectors: Dict[str, Tuple[float, ...]] = field(default_factory=dict)  # colour and vector properties
    properties: frozenset = frozenset()  # every property the shader declares (empty if it cannot be read)

    def declares(self, name: str) -> bool:
        """Does this material's shader have the property? Saved values alone do not count when the
        shader can be read, because a material keeps values from shaders it used before."""
        if self.properties:
            return name in self.properties
        return name in self.slots or name in self.vectors


VERTEX_FLOATS = 9  # position (3), normal (3), uv (2), alpha-cut strength (1)

# Alpha of Unity's built-in default textures, used when a slot is empty.
DEFAULT_TEXTURE_ALPHA = {"white": 1.0, "black": 0.0, "gray": 0.5, "bump": 0.5, "red": 0.0}

# Shaders whose vertex stage hides geometry depending on textures. The compiled shader in the
# bundle cannot be run here, so their rules are reproduced in _vertex_rules() below.
RULE_SHADERS = ("Hoggy/Hat", "Hoggy/Hair")

# Shaders the preview draws faithfully enough as a lit, textured surface.
KNOWN_SHADER_PREFIXES = ("Standard", "VRM/", "Unlit/", "UniGLTF/", "Legacy Shaders/", "Hoggy/", "Universal Render Pipeline/")


@dataclass
class DrawBatch:
    material: int
    vertices: np.ndarray  # (n, VERTEX_FLOATS) float32, already expanded per triangle corner
    renderer: str = ""
    hidden: Optional[np.ndarray] = None  # per corner: removed by the shader's vertex stage


PRESET_NAMES = {1: "Neutral", 2: "A", 3: "I", 4: "U", 5: "E", 6: "O", 7: "Blink", 8: "Joy", 9: "Angry",
                10: "Sorrow", 11: "Fun", 12: "LookUp", 13: "LookDown", 14: "LookLeft", 15: "LookRight",
                16: "Blink_L", 17: "Blink_R"}


@dataclass
class Expression:
    """A VRM blend shape clip: what VSeeFace triggers from tracking or a hotkey."""

    name: str
    preset: int = 0
    binary: bool = False
    shapes: List[Tuple[str, int, float]] = field(default_factory=list)  # (mesh path, channel, weight 0-100)
    materials: List[Tuple[str, str, Tuple[float, ...], Tuple[float, ...]]] = field(default_factory=list)
    previewable: bool = False
    description: str = ""

    @property
    def custom(self) -> bool:
        return self.preset not in PRESET_NAMES


class _Part:
    """One renderer's mesh, kept in local space so it can be re-posed when expressions change."""

    def __init__(self, name: str, path: str, mesh, positions, normals, uvs, blended, own_world, default_weights,
                 uv1=None, colours=None):
        self.name, self.path, self.mesh = name, path, mesh
        self.positions, self.normals, self.uvs = positions, normals, uvs
        self.uv1, self.colours = uv1, colours  # second UV set and vertex colours, when the mesh has them
        self.blended, self.own_world = blended, own_world
        self.default_weights: Dict[int, float] = default_weights
        self.submeshes: List[Tuple[int, np.ndarray]] = []  # (batch index, corner indices)
        self.applied: Dict[int, float] = {}
        self._shape_cache: Dict[int, Optional[tuple]] = {}

    def channel_names(self) -> List[str]:
        shapes = getattr(self.mesh, "m_Shapes", None)
        return [c.name for c in (getattr(shapes, "channels", None) or [])]

    def _shape(self, channel: int) -> Optional[tuple]:
        if channel in self._shape_cache:
            return self._shape_cache[channel]
        result = None
        try:
            shapes = self.mesh.m_Shapes
            info = shapes.channels[channel]
            frame_index = info.frameIndex + max(info.frameCount, 1) - 1  # the fully applied frame
            frame = shapes.shapes[frame_index]
            full = float(shapes.fullWeights[frame_index]) if frame_index < len(shapes.fullWeights) else 100.0
            vertices = shapes.vertices[frame.firstVertex: frame.firstVertex + frame.vertexCount]
            indices = np.fromiter((v.index for v in vertices), dtype=np.int64, count=len(vertices))
            moves = np.array([(v.vertex.x, v.vertex.y, v.vertex.z) for v in vertices], dtype=np.float64).reshape(-1, 3)
            turns = None
            if getattr(frame, "hasNormals", False):
                turns = np.array([(v.normal.x, v.normal.y, v.normal.z) for v in vertices], dtype=np.float64).reshape(-1, 3)
            keep = (indices >= 0) & (indices < len(self.positions))
            result = (indices[keep], moves[keep], turns[keep] if turns is not None else None, full or 100.0)
        except Exception:
            result = None
        self._shape_cache[channel] = result
        return result

    def pose(self, weights: Dict[int, float], batches: List["DrawBatch"], rules=None) -> None:
        """Apply blend shape weights, skin to world space and refresh this part's draw batches.

        rules(batch_index, part, corners) may return (hidden, cut): which corners the shader's
        vertex stage removes, and how strongly transparent pixels are cut away at each corner.
        """
        positions = self.positions
        normals = self.normals
        active = {c: w for c, w in weights.items() if abs(w) > 1e-4}
        if active:
            positions = positions.copy()
            normals = normals.copy() if normals is not None else None
            for channel, weight in active.items():
                shape = self._shape(channel)
                if shape is None:
                    continue
                indices, moves, turns, full = shape
                factor = weight / full
                np.add.at(positions, indices, moves * factor)
                if normals is not None and turns is not None:
                    np.add.at(normals, indices, turns * factor)
        self.applied = dict(active)

        count = len(positions)
        homogeneous = np.concatenate([positions, np.ones((count, 1))], axis=1)
        if self.blended is not None:
            world = np.einsum("nij,nj->ni", self.blended, homogeneous)[:, :3]
            world_normals = np.einsum("nij,nj->ni", self.blended[:, :3, :3], normals) if normals is not None else None
        else:
            world = (homogeneous @ self.own_world.T)[:, :3]
            world_normals = normals @ self.own_world[:3, :3].T if normals is not None else None

        # Unity (left-handed) -> OpenGL (right-handed).
        world[:, 0] *= -1.0
        if world_normals is not None:
            world_normals[:, 0] *= -1.0

        # Where a shader "removes" a vertex it moves it to the object's origin, which
        # collapses the triangles to nothing.
        origin = self.own_world[:3, 3] * np.array([-1.0, 1.0, 1.0])

        for batch_index, corners in self.submeshes:
            corner_positions = world[corners]
            corner_normals = world_normals[corners] if world_normals is not None else _flat_normals(corner_positions)
            lengths = np.linalg.norm(corner_normals, axis=1, keepdims=True)
            corner_normals = corner_normals / np.where(lengths < 1e-9, 1.0, lengths)
            hidden, cut = rules(batch_index, self, corners) if rules is not None else (None, None)
            if hidden is not None and hidden.any():
                corner_positions = corner_positions.copy()
                corner_positions[hidden] = origin
            else:
                hidden = None
            cut_column = np.zeros((len(corners), 1)) if cut is None else np.asarray(cut, dtype=np.float64).reshape(-1, 1)
            packed = np.concatenate([corner_positions, corner_normals, self.uvs[corners], cut_column], axis=1)
            batches[batch_index].vertices = np.ascontiguousarray(packed, dtype=np.float32)
            batches[batch_index].hidden = hidden


@dataclass
class Scene:
    materials: List[SceneMaterial] = field(default_factory=list)
    batches: List[DrawBatch] = field(default_factory=list)
    bounds_min: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    bounds_max: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))
    head: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)
    expressions: List[Expression] = field(default_factory=list)
    active_expressions: List[str] = field(default_factory=list)
    parts: List[_Part] = field(default_factory=list, repr=False)
    base_materials: List[SceneMaterial] = field(default_factory=list, repr=False)
    image_for: Optional[Callable[[TexKey], Optional[Image.Image]]] = field(default=None, repr=False)
    _alpha_cache: Dict[TexKey, Optional[np.ndarray]] = field(default_factory=dict, repr=False)

    # ------------------------------------------------- shader vertex rules

    def _alpha(self, key: Optional[TexKey]) -> Optional[np.ndarray]:
        """Alpha channel of a texture as it currently stands (replacements included), or None if absent."""
        if key is None or self.image_for is None:
            return None
        if key not in self._alpha_cache:
            try:
                image = self.image_for(key)
                self._alpha_cache[key] = None if image is None else \
                    np.asarray(image.convert("RGBA").getchannel("A"), dtype=np.float32) / 255.0
            except Exception:
                self._alpha_cache[key] = None
        return self._alpha_cache[key]

    def sample_alpha(self, material: SceneMaterial, slot: str, uv: np.ndarray) -> np.ndarray:
        """What tex2Dlod(slot, uv).a gives in the shader: bilinear, repeating, mip 0."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        alpha = self._alpha(material.slots.get(slot))
        if alpha is None:
            # Empty slot: the shader's declared default. A slot nobody declares reads as transparent.
            default = material.defaults.get(slot, "white" if slot in material.slots else "black")
            return np.full(len(uv), DEFAULT_TEXTURE_ALPHA.get(default, 1.0))
        height, width = alpha.shape
        x = (uv[:, 0] % 1.0) * width - 0.5
        y = ((1.0 - uv[:, 1]) % 1.0) * height - 0.5
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        x1, y1 = (x0 + 1) % width, (y0 + 1) % height
        x0, y0 = x0 % width, y0 % height
        top = alpha[y0, x0] * (1 - fx) + alpha[y0, x1] * fx
        bottom = alpha[y1, x0] * (1 - fx) + alpha[y1, x1] * fx
        return top * (1 - fy) + bottom * fy

    def _vertex_rules(self, batch_index: int, part: _Part, corners: np.ndarray):
        """Reproduce the vertex stage of the shaders listed in RULE_SHADERS.

        These shaders have changed over time (a second hat came and went), and the compiled code
        in a bundle cannot be read. Each test is therefore applied only when the shader in this
        particular file declares the property it works with, so older and newer exports both
        preview correctly. A property the shader does not declare is never sampled.
        """
        material = self.materials[self.batches[batch_index].material]
        count = len(corners)
        has = material.declares
        if material.shader == "Hoggy/Hat":
            # The hat is removed where its texture is transparent at the vertex's on/off spot,
            # which every vertex carries in its second UV set.
            spots = part.uv1[corners] if part.uv1 is not None else np.zeros((count, 2))
            hidden = self.sample_alpha(material, "_MainTex", spots) < 0.5
            cut = None
            if has("_OverrideTex"):
                # Two-hat version: this hat steps aside when the texture of the hat that replaces it
                # is painted at that hat's spot, and parts with red vertex colour (the badge) have
                # their transparent pixels cut away.
                probe = material.vectors.get("_OverrideProbe", (0.5, 0.5, 0.0, 0.0))
                if self.sample_alpha(material, "_OverrideTex", np.array([probe[:2]]))[0] >= 0.5:
                    hidden = np.ones(count, dtype=bool)
                cut = part.colours[corners, 0] if part.colours is not None else None
            return hidden, cut
        if material.shader == "Hoggy/Hair":
            # The hair steps aside while a hat texture is painted at its on/off spot.
            if has("_HatProbes"):
                # Two-hat version: both spots live in one vector, and a tint alpha of 0.5 or more
                # keeps the hair regardless (its "hide hat" expression raises it).
                probes = material.vectors.get("_HatProbes", (0.5, 0.5, 0.5, 0.5))
                worn = self.sample_alpha(material, "_HatTex", np.array([probes[0:2]]))[0]
                if has("_HatTex2"):
                    worn = max(worn, self.sample_alpha(material, "_HatTex2", np.array([probes[2:4]]))[0])
                keep = material.colour[3] >= 0.5
            else:
                probe = material.vectors.get("_HatProbe", (0.5, 0.5, 0.0, 0.0))
                worn = self.sample_alpha(material, "_HatTex", np.array([probe[0:2]]))[0] if has("_HatTex") else 0.0
                keep = False
            if worn >= 0.5 and not keep:
                return np.ones(count, dtype=bool), None
        return None, None

    def _rule_parts(self) -> List[_Part]:
        return [part for part in self.parts
                if any(self.materials[self.batches[index].material].shader in RULE_SHADERS
                       for index, _ in part.submeshes)]

    def probe_keys(self) -> List[TexKey]:
        """Textures that decide what is visible, on top of the ones that are drawn."""
        keys: List[TexKey] = []
        for material in self.materials:
            if material.shader in RULE_SHADERS:
                for key in material.slots.values():
                    if key is not None and key not in keys:
                        keys.append(key)
        return keys

    def refresh_visibility(self) -> List[int]:
        """Re-run the vertex rules (a texture or a material value changed). Returns changed batches."""
        changed: List[int] = []
        for part in self._rule_parts():
            part.pose(part.applied, self.batches, self._vertex_rules)
            changed.extend(index for index, _ in part.submeshes)
        if changed:
            self.update_bounds()  # a hat appearing or the hair coming back changes the model's height
        return changed

    def update_bounds(self) -> None:
        """Bounds of what is actually drawn: without vertices a shader removed or runtime-only screens."""
        visible = [batch.vertices[:, :3] if batch.hidden is None else batch.vertices[~batch.hidden, :3]
                   for batch in self.batches if self.materials[batch.material].mode != "hidden"]
        visible = [positions for positions in visible if len(positions)] or [b.vertices[:, :3] for b in self.batches]
        positions = np.concatenate(visible, axis=0)
        finite = positions[np.isfinite(positions).all(axis=1)]
        if len(finite):
            self.bounds_min = finite.min(axis=0)
            self.bounds_max = finite.max(axis=0)

    def texture_changed(self, key: TexKey) -> List[int]:
        """Call when a texture was replaced, removed or reverted. Returns the batches to re-upload."""
        self._alpha_cache.pop(key, None)
        return self.refresh_visibility() if key in self.probe_keys() else []

    def parts_for(self, relative_path: str) -> List[_Part]:
        wanted = relative_path.strip("/")
        return [p for p in self.parts if p.path == wanted or p.path.endswith("/" + wanted)]

    def set_expressions(self, names) -> List[int]:
        """Switch the given expressions on (all others off). Returns the draw batches that changed."""
        wanted = [e for e in self.expressions if e.name in set(names)]
        self.active_expressions = [e.name for e in wanted]

        targets: Dict[int, Dict[int, float]] = {id(p): dict(p.default_weights) for p in self.parts}
        for expression in wanted:
            for path, channel, weight in expression.shapes:
                for part in self.parts_for(path):
                    weights = targets[id(part)]
                    weights[channel] = weights.get(channel, 0.0) + weight
        changed: List[int] = []
        for part in self.parts:
            weights = {c: max(0.0, min(100.0, w)) for c, w in targets[id(part)].items() if abs(w) > 1e-4}
            if weights != part.applied:
                part.pose(weights, self.batches, self._vertex_rules)
                changed.extend(index for index, _ in part.submeshes)

        # Material bindings: start from the stored values, then add each active clip's change.
        for index, base in enumerate(self.base_materials):
            material = self.materials[index]
            material.colour, material.emission_colour = base.colour, base.emission_colour
            material.main_st, material.emission_st = base.main_st, base.emission_st
            material.vectors = dict(base.vectors)
        for expression in wanted:
            for material_name, value_name, target, base_value in expression.materials:
                delta = tuple(t - b for t, b in zip(target, base_value))
                for material in self.materials:
                    if material.name == material_name:
                        _apply_material_delta(material, value_name, delta)
        # A material value can flip a vertex rule (the hair tint's alpha, for one).
        for index in self.refresh_visibility():
            if index not in changed:
                changed.append(index)
        return changed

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

    def path(self, object_key: TexKey) -> str:
        """Slash-separated object names from the top of the hierarchy down to this object."""
        names: List[str] = []
        cursor = self.transform_of_object.get(object_key)
        if cursor is None:
            return self.object_name.get(object_key, "")
        while cursor is not None and len(names) < 512:
            owner = self.object_of_transform.get(cursor)
            names.append(self.object_name.get(owner, "") if owner else "")
            cursor = self.parent.get(cursor)
        return "/".join(reversed(names))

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


def _shader_texture_defaults(material) -> Dict[str, str]:
    """The default texture each slot of the material's shader declares ("white", "black", ...)."""
    try:
        properties = material.m_Shader.read().m_ParsedForm.m_PropInfo.m_Props
    except Exception:
        return {}
    defaults: Dict[str, str] = {}
    for prop in properties:
        if int(getattr(prop, "m_Type", -1)) != 4:  # 4 = texture
            continue
        name = (getattr(getattr(prop, "m_DefTexture", None), "m_DefaultName", "") or "").strip().lower()
        name = "gray" if name in ("", "grey") else name
        defaults[str(prop.m_Name)] = name if name in DEFAULT_TEXTURE_ALPHA else "gray"
    return defaults


def _material_from(material, file_name: str, bundle: AvatarBundle) -> SceneMaterial:
    result = SceneMaterial(name=getattr(material, "m_Name", "") or "material", shader=shader_name(material))
    saved = material.m_SavedProperties
    result.defaults = _shader_texture_defaults(material)
    try:
        result.properties = frozenset(
            str(prop.m_Name) for prop in material.m_Shader.read().m_ParsedForm.m_PropInfo.m_Props)
    except Exception:
        result.properties = frozenset()
    transforms: Dict[str, Tuple[float, float, float, float]] = {}
    runtime_slots = set()  # slots fed by a render texture, which only has content while VSeeFace runs
    for slot, tex_env in _pairs(getattr(saved, "m_TexEnvs", None)):
        slot = str(slot)
        pptr = getattr(tex_env, "m_Texture", None)
        key = None
        if getattr(pptr, "m_PathID", 0) and not getattr(pptr, "m_FileID", 0):
            candidate = (file_name, pptr.m_PathID)
            if bundle.entry(candidate) is not None:
                key = candidate
            else:
                try:
                    if pptr.deref().type.name != "Texture2D":
                        runtime_slots.add(slot)
                except Exception:
                    pass  # points at an object that is not in the file: an empty slot
        scale, offset = getattr(tex_env, "m_Scale", None), getattr(tex_env, "m_Offset", None)
        transforms[slot] = (getattr(scale, "x", 1.0), getattr(scale, "y", 1.0),
                            getattr(offset, "x", 0.0), getattr(offset, "y", 0.0))
        result.slots[slot] = key
    colours = {str(k): v for k, v in _pairs(getattr(saved, "m_Colors", None))}
    floats = {str(k): float(v) for k, v in _pairs(getattr(saved, "m_Floats", None))}
    result.vectors = {name: (c.r, c.g, c.b, c.a) for name, c in colours.items()}

    # The slot that holds the base colour. Only when the shader has none of the usual names
    # is another filled slot taken instead.
    main_slot = next((slot for slot in MAIN_TEXTURE_SLOTS if slot in result.slots), None)
    if main_slot is None:
        main_slot = next((slot for slot, key in result.slots.items()
                          if key is not None and not NOT_A_COLOUR_MAP.search(slot)), None)
    if main_slot is not None:
        result.main_tex = result.slots[main_slot]
        result.main_st = transforms[main_slot]
        result.main_default = result.defaults.get(main_slot, "white")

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
            if slot in result.slots:
                result.emission_tex, result.emission_st = result.slots[slot], transforms[slot]
                result.emission_default = result.defaults.get(slot, "white")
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
    if main_slot in runtime_slots:
        result.mode = "hidden"  # a screen for a render texture: nothing to show in a still preview
    return result


def _flat_normals(positions: np.ndarray) -> np.ndarray:
    tri = positions.reshape(-1, 3, 3)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.repeat(normals, 3, axis=0)


def _apply_material_delta(material: SceneMaterial, value_name: str, delta: Tuple[float, ...]) -> None:
    delta = tuple(delta) + (0.0,) * (4 - len(delta))
    if value_name in material.vectors:
        material.vectors[value_name] = tuple(c + d for c, d in zip(material.vectors[value_name], delta))
    if value_name in MAIN_COLOUR_SLOTS:
        material.colour = tuple(max(0.0, c + d) for c, d in zip(material.colour, delta))
    elif value_name in EMISSION_COLOUR_SLOTS:
        material.emission_colour = tuple(max(0.0, min(1.5, c + d)) for c, d in zip(material.emission_colour, delta[:3]))
    elif "_ST" in value_name:
        slot, _, suffix = value_name.partition("_ST")
        # "_ST" moves both axes, "_ST_S" only U (scale.x, offset.x), "_ST_T" only V.
        mask = {"": (1, 1, 1, 1), "_S": (1, 0, 1, 0), "_T": (0, 1, 0, 1)}.get(suffix, (1, 1, 1, 1))
        change = tuple(d * m for d, m in zip(delta, mask))
        if slot in EMISSION_TEXTURE_SLOTS:
            material.emission_st = tuple(c + d for c, d in zip(material.emission_st, change))
        else:
            material.main_st = tuple(c + d for c, d in zip(material.main_st, change))


def _vector(node) -> Tuple[float, ...]:
    if isinstance(node, dict):
        if "r" in node:
            return (node.get("r", 0.0), node.get("g", 0.0), node.get("b", 0.0), node.get("a", 0.0))
        return (node.get("x", 0.0), node.get("y", 0.0), node.get("z", 0.0), node.get("w", 0.0))
    return (0.0, 0.0, 0.0, 0.0)


def _read_expressions(objects, scene: Scene) -> List[Expression]:
    """Collect the VRM blend shape clips, in the order the avatar lists them."""
    clips: Dict[TexKey, Expression] = {}
    order: List[TexKey] = []
    for obj in objects:
        if obj.type.name != "MonoBehaviour":
            continue
        try:
            tree = obj.read_typetree()
        except Exception:
            continue
        file_name = obj.assets_file.name
        if "Clips" in tree and isinstance(tree["Clips"], list):
            for pptr in tree["Clips"]:
                if isinstance(pptr, dict) and pptr.get("m_PathID"):
                    order.append((file_name, pptr["m_PathID"]))
            continue
        if "BlendShapeName" not in tree or "Values" not in tree:
            continue
        preset = int(tree.get("Preset", 0) or 0)
        name = (tree.get("BlendShapeName") or "").strip() or PRESET_NAMES.get(preset, "") \
            or (tree.get("m_Name") or "").replace("BlendShape.", "").strip() or "expression"
        expression = Expression(name=name, preset=preset, binary=bool(tree.get("IsBinary", 0)))
        for value in tree.get("Values") or []:
            try:
                expression.shapes.append((str(value["RelativePath"]), int(value["Index"]), float(value["Weight"])))
            except (KeyError, TypeError, ValueError):
                continue
        for value in tree.get("MaterialValues") or []:
            try:
                expression.materials.append((str(value["MaterialName"]), str(value["ValueName"]),
                                             _vector(value["TargetValue"]), _vector(value["BaseValue"])))
            except (KeyError, TypeError):
                continue
        clips[(file_name, obj.path_id)] = expression

    ordered = [clips.pop(key) for key in order if key in clips] + list(clips.values())
    material_names = {m.name for m in scene.materials}
    seen = set()
    result: List[Expression] = []
    for expression in ordered:
        if expression.name in seen:
            continue
        seen.add(expression.name)
        notes: List[str] = []
        for path, channel, weight in expression.shapes:
            if abs(weight) < 1e-4:
                continue
            for part in scene.parts_for(path):
                names = part.channel_names()
                if 0 <= channel < len(names):
                    expression.previewable = True
                    notes.append(f"{part.name}: {names[channel]} {weight:.0f}%")
        for material_name, value_name, _, _ in expression.materials:
            if material_name in material_names:
                expression.previewable = True
                notes.append(f"material {material_name}: {value_name}")
        expression.description = "\n".join(notes) if notes else \
            "Nothing to show in the preview (it drives an animation or bones, or has no values)."
        result.append(expression)
    # Custom clips (the hotkey ones) first, then the standard VRM presets.
    return sorted(result, key=lambda e: (not e.custom, 0))


def build_scene(bundle: AvatarBundle) -> Scene:
    scene = Scene()
    scene.image_for = lambda key: bundle.render_image(bundle.entry(key))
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
            uv1 = None
            if handler.m_UV1 and len(handler.m_UV1) == count:
                uv1 = np.asarray(handler.m_UV1, dtype=np.float64)[:, :2]
            colours = None
            if handler.m_Colors and len(handler.m_Colors) == count:
                colours = np.asarray(handler.m_Colors, dtype=np.float64)
                if colours.size and colours.max() > 1.5:  # stored as bytes
                    colours = colours / 255.0

            own_world = hierarchy.world(hierarchy.transform_of_object.get(owner))
            bones = list(getattr(renderer, "m_Bones", None) or []) if type_name == "SkinnedMeshRenderer" else []
            bind_poses = list(getattr(mesh, "m_BindPose", None) or [])
            skinned = (
                bones and bind_poses
                and handler.m_BoneIndices and handler.m_BoneWeights
                and len(handler.m_BoneIndices) == count and len(handler.m_BoneWeights) == count
            )

            blended = None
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

            default_weights = {
                index: float(weight)
                for index, weight in enumerate(getattr(renderer, "m_BlendShapeWeights", None) or [])
                if abs(float(weight)) > 1e-4
            }
            part = _Part(label, hierarchy.path(owner), mesh, positions, normals, uvs, blended, own_world,
                         default_weights, uv1, colours)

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
                scene.batches.append(DrawBatch(material_id, np.zeros((0, VERTEX_FLOATS), np.float32), label))
                part.submeshes.append((len(scene.batches) - 1, index_array))
            if part.submeshes:
                part.pose(default_weights, scene.batches, scene._vertex_rules)
                scene.parts.append(part)
        except Exception as exc:
            scene.warnings.append(f"Skipped '{label}': {exc}")

    if not scene.batches:
        raise ValueError("No drawable meshes were found in this avatar.")

    scene.update_bounds()
    scene.head = _find_head(hierarchy, bone_keys, scene)
    scene.base_materials = [replace(material, vectors=dict(material.vectors)) for material in scene.materials]
    try:
        scene.expressions = _read_expressions(objects, scene)
    except Exception as exc:
        scene.warnings.append(f"Expressions could not be read: {exc}")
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
