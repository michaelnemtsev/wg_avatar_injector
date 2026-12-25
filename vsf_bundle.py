"""Reading, inspecting and rewriting textures inside a .vsfavatar (Unity asset bundle).

Nothing in here depends on the UI. Textures are discovered generically: every
Texture2D in the bundle is listed, and its role is resolved from whatever
materials, sprites and scripts point at it, so the code does not rely on
particular texture names, shaders or property names.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import UnityPy
from PIL import Image
from UnityPy.enums import TextureFormat
from UnityPy.export import Texture2DConverter

Image.MAX_IMAGE_PIXELS = None  # avatar textures can legitimately be 8K

TexKey = Tuple[str, int]  # (serialized file name, path id)

PREVIEW_SIZE = 512
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tga", ".tif", ".tiff", ".webp", ".gif")
THUMBNAIL_HINTS = ("thumbnail", "thumb", "cover", "icon", "preview")
OTHER_TEXTURE_TYPES = {"Texture2DArray", "Texture3D", "Cubemap", "CubemapArray", "RenderTexture"}

# Friendly names for the texture slots of the shaders VSeeFace avatars normally
# use (Standard, MToon, UTS, lilToon, URP Lit). Unknown slots fall back to the
# raw property name, so nothing is hidden.
ROLE_LABELS = {
    "_MainTex": "Base colour",
    "_BaseMap": "Base colour",
    "_BaseColorMap": "Base colour",
    "_BaseTex": "Base colour",
    "_EmissionMap": "Emission (glow)",
    "_EmissiveMap": "Emission (glow)",
    "_BumpMap": "Normal map",
    "_NormalMap": "Normal map",
    "_DetailNormalMap": "Detail normal map",
    "_DetailAlbedoMap": "Detail colour",
    "_DetailMask": "Detail mask",
    "_MetallicGlossMap": "Metallic / smoothness",
    "_SpecGlossMap": "Specular / smoothness",
    "_OcclusionMap": "Occlusion",
    "_ParallaxMap": "Height map",
    "_ShadeTexture": "Shade colour",
    "_1st_ShadeMap": "Shade colour (1st)",
    "_2nd_ShadeMap": "Shade colour (2nd)",
    "_ShadingGradeTexture": "Shading grade",
    "_ReceiveShadowTexture": "Shadow receive mask",
    "_SphereAdd": "Matcap",
    "_MatCap": "Matcap",
    "_MatCapTex": "Matcap",
    "_RimTexture": "Rim light",
    "_OutlineWidthTexture": "Outline width",
    "_UvAnimMaskTexture": "UV animation mask",
    # Hoggy/Hat and Hoggy/Hair: textures that switch geometry on and off.
    "_HatTex": "Hides the hair while painted",
    "_HatTex2": "Hides the hair while painted",
    "_OverrideTex": "Replaces this hat while painted",
}

_NO_ALPHA_FORMATS = {
    "DXT1", "DXT1Crunched", "RGB24", "BGR24", "RGB565", "RGB9e5Float",
    "ETC_RGB4", "ETC_RGB4Crunched", "ETC_RGB4_3DS", "ETC2_RGB", "ATC_RGB4",
    "PVRTC_RGB2", "PVRTC_RGB4", "BC4", "BC5", "BC6H",
    "R8", "R16", "RG16", "RHalf", "RGHalf", "RFloat", "RGFloat", "EAC_R",
    "EAC_R_SIGNED", "EAC_RG", "EAC_RG_SIGNED", "YUY2",
}


@dataclass
class Usage:
    """One place a texture is referenced from."""

    kind: str  # "material" | "sprite" | "script"
    owner: str  # material / sprite / script name
    slot: str  # shader property or script field
    shader: str = ""
    renderers: List[str] = field(default_factory=list)

    @property
    def role(self) -> str:
        if self.kind == "material":
            return ROLE_LABELS.get(self.slot, self.slot)
        if self.kind == "sprite":
            return "Sprite"
        return self.slot


@dataclass
class TextureEntry:
    key: TexKey
    name: str
    width: int
    height: int
    format_name: str
    mip_count: int
    usages: List[Usage] = field(default_factory=list)
    is_thumbnail: bool = False
    preview: Optional[Image.Image] = None
    decode_error: str = ""
    override: Optional[Image.Image] = None
    override_label: str = ""
    override_kind: str = ""  # "file" | "clipboard" | "blank" | "render" | "render-auto" | "removed"
    removed: bool = False  # delete the texture from the saved file and empty every slot that used it

    @property
    def supports_alpha(self) -> bool:
        return self.format_name not in _NO_ALPHA_FORMATS

    @property
    def category(self) -> str:
        if self.is_thumbnail:
            return "thumbnail"
        if any(u.kind in ("material", "sprite") for u in self.usages):
            return "skin"
        return "other"

    @property
    def modified(self) -> bool:
        return self.override is not None or self.removed

    @property
    def role_summary(self) -> str:
        if self.is_thumbnail:
            return "Avatar thumbnail"
        seen: List[str] = []
        # What the texture is drawn as comes first, switching roles after it.
        for usage in sorted(self.usages, key=lambda u: (u.role != "Base colour", "while painted" in u.role)):
            text = f"{usage.role} · {usage.owner}" if usage.owner else usage.role
            if text not in seen:
                seen.append(text)
        return ", ".join(seen) if seen else "Not referenced by any material"

    @property
    def info_line(self) -> str:
        mips = f" · {self.mip_count} mips" if self.mip_count > 1 else ""
        return f"{self.width}×{self.height} · {self.format_name}{mips}"

    def usage_details(self) -> str:
        lines = [f"{self.name}", self.info_line]
        if self.is_thumbnail:
            lines.append("Shown in the VSeeFace avatar picker.")
        for usage in self.usages:
            if usage.kind == "material":
                shader = f" [{usage.shader}]" if usage.shader else ""
                lines.append(f"• {usage.role} ({usage.slot}) of material '{usage.owner}'{shader}")
                if usage.renderers:
                    lines.append("   on: " + ", ".join(usage.renderers))
            elif usage.kind == "sprite":
                lines.append(f"• Sprite '{usage.owner}'")
            else:
                lines.append(f"• Field '{usage.slot}' of script {usage.owner}")
        if not self.usages:
            lines.append("Not referenced by any material, sprite or script.")
        return "\n".join(lines)


def _pairs(container) -> Iterable[Tuple[str, object]]:
    """Material property tables are a list of pairs or a dict, keyed by str or FastPropertyName."""
    if container is None:
        return []
    items = container.items() if isinstance(container, dict) else container
    result = []
    for item in items:
        try:
            key, value = item
        except (TypeError, ValueError):
            continue
        result.append((getattr(key, "name", key), value))
    return result


def _format_name(value) -> str:
    try:
        return TextureFormat(int(value)).name
    except (ValueError, TypeError):
        return f"format {value}"


def shader_name(material) -> str:
    try:
        shader = material.m_Shader.read()
    except Exception:
        return ""
    parsed = getattr(shader, "m_ParsedForm", None)
    return getattr(parsed, "m_Name", None) or getattr(shader, "m_Name", "") or ""


def safe_file_stem(name: str) -> str:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    stem = re.sub(r"\.(png|jpe?g|tga|bmp|psd|tiff?)$", "", stem, flags=re.IGNORECASE)
    return stem or "texture"


class AvatarBundle:
    """A loaded .vsfavatar plus the pending texture overrides."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.env = UnityPy.load(self.path)
        if not list(self.env.objects):
            raise ValueError("This file does not look like a Unity asset bundle (no objects found).")
        self.textures: List[TextureEntry] = []
        self.other_texture_objects: List[str] = []
        self.material_slots: List[Tuple[str, str, List[Tuple[str, str]], List[str]]] = []
        self._readers: Dict[TexKey, object] = {}
        self._scan()

    # ------------------------------------------------------------------ scan

    def _scan(self) -> None:
        objects = list(self.env.objects)
        entries: Dict[TexKey, TextureEntry] = {}

        for obj in objects:
            type_name = obj.type.name
            if type_name == "Texture2D":
                key = (obj.assets_file.name, obj.path_id)
                self._readers[key] = obj
                try:
                    data = obj.read()
                    entries[key] = TextureEntry(
                        key=key,
                        name=getattr(data, "m_Name", "") or f"texture {obj.path_id}",
                        width=int(getattr(data, "m_Width", 0) or 0),
                        height=int(getattr(data, "m_Height", 0) or 0),
                        format_name=_format_name(getattr(data, "m_TextureFormat", None)),
                        mip_count=int(getattr(data, "m_MipCount", 1) or 1),
                    )
                except Exception as exc:  # unreadable object: still list it
                    entries[key] = TextureEntry(
                        key=key, name=f"texture {obj.path_id}", width=0, height=0,
                        format_name="unknown", mip_count=1, decode_error=f"Could not read: {exc}",
                    )
            elif type_name in OTHER_TEXTURE_TYPES:
                try:
                    name = getattr(obj.read(), "m_Name", "") or "?"
                except Exception:
                    name = "?"
                self.other_texture_objects.append(f"{type_name} '{name}'")

        # Which renderers use which material.
        material_renderers: Dict[TexKey, List[str]] = {}
        for obj in objects:
            if obj.type.name not in ("SkinnedMeshRenderer", "MeshRenderer", "ParticleSystemRenderer",
                                     "TrailRenderer", "LineRenderer"):
                continue
            try:
                renderer = obj.read()
                try:
                    owner_name = renderer.m_GameObject.read().m_Name
                except Exception:
                    owner_name = obj.type.name
                for pptr in getattr(renderer, "m_Materials", None) or []:
                    if getattr(pptr, "m_PathID", 0) and not getattr(pptr, "m_FileID", 0):
                        names = material_renderers.setdefault((obj.assets_file.name, pptr.m_PathID), [])
                        if owner_name not in names:
                            names.append(owner_name)
            except Exception:
                continue

        # Material texture slots, for any shader.
        for obj in objects:
            if obj.type.name != "Material":
                continue
            try:
                material = obj.read()
                saved = material.m_SavedProperties
                shader = shader_name(material)
                renderers = sorted(material_renderers.get((obj.assets_file.name, obj.path_id), []))
                filled: List[Tuple[str, str]] = []
                empty: List[str] = []
                for slot, tex_env in _pairs(getattr(saved, "m_TexEnvs", None)):
                    pptr = getattr(tex_env, "m_Texture", None)
                    path_id = getattr(pptr, "m_PathID", 0)
                    if not path_id:
                        empty.append(str(slot))
                        continue
                    if getattr(pptr, "m_FileID", 0):
                        filled.append((str(slot), "<texture in another file>"))
                        continue
                    key = (obj.assets_file.name, path_id)
                    entry = entries.get(key)
                    if entry is None:
                        filled.append((str(slot), "<not a Texture2D>"))
                        continue
                    filled.append((str(slot), entry.name))
                    entry.usages.append(Usage("material", material.m_Name, str(slot), shader, renderers))
                self.material_slots.append((material.m_Name, shader, filled, empty))
            except Exception:
                continue

        # Sprites.
        for obj in objects:
            if obj.type.name != "Sprite":
                continue
            try:
                sprite = obj.read()
                pptr = sprite.m_RD.texture
                entry = entries.get((obj.assets_file.name, pptr.m_PathID))
                if entry is not None and not pptr.m_FileID:
                    entry.usages.append(Usage("sprite", sprite.m_Name, "texture"))
            except Exception:
                continue

        # Script fields (this is how the VRM meta thumbnail is referenced).
        for obj in objects:
            if obj.type.name != "MonoBehaviour":
                continue
            try:
                tree = obj.read_typetree()
            except Exception:
                continue
            hits: List[Tuple[str, int]] = []
            self._collect_pptrs(tree, "", hits)
            if not hits:
                continue
            script = ""
            try:
                script = obj.read().m_Script.read().m_ClassName
            except Exception:
                script = tree.get("m_Name", "") or "script"
            for field_name, path_id in hits:
                entry = entries.get((obj.assets_file.name, path_id))
                if entry is None:
                    continue
                entry.usages.append(Usage("script", script, field_name))
                if any(hint in field_name.lower() for hint in ("thumbnail", "icon")):
                    entry.is_thumbnail = True

        # Fallback when no script field marks a thumbnail: an unreferenced texture with a telling name.
        if not any(e.is_thumbnail for e in entries.values()):
            for entry in entries.values():
                unreferenced = not any(u.kind in ("material", "sprite") for u in entry.usages)
                if unreferenced and any(hint in entry.name.lower() for hint in THUMBNAIL_HINTS):
                    entry.is_thumbnail = True
                    break

        order = {"skin": 0, "thumbnail": 1, "other": 2}
        self.textures = sorted(entries.values(), key=lambda e: (order[e.category], e.name.lower()))

    @staticmethod
    def _collect_pptrs(node, field_name: str, hits: List[Tuple[str, int]]) -> None:
        if isinstance(node, dict):
            if set(node.keys()) == {"m_FileID", "m_PathID"}:
                if node["m_PathID"] and not node["m_FileID"] and field_name not in ("m_GameObject", "m_Script"):
                    hits.append((field_name, node["m_PathID"]))
                return
            for key, value in node.items():
                AvatarBundle._collect_pptrs(value, str(key), hits)
        elif isinstance(node, (list, tuple)):
            for value in node:
                AvatarBundle._collect_pptrs(value, field_name, hits)

    # ---------------------------------------------------------------- images

    def entry(self, key: TexKey) -> Optional[TextureEntry]:
        for entry in self.textures:
            if entry.key == key:
                return entry
        return None

    @property
    def thumbnail_entry(self) -> Optional[TextureEntry]:
        for entry in self.textures:
            if entry.is_thumbnail:
                return entry
        return None

    def original_image(self, entry: TextureEntry) -> Image.Image:
        """Decode the texture as stored in the source file (full resolution, RGBA)."""
        data = self._readers[entry.key].read()
        return data.image.convert("RGBA")

    def current_image(self, entry: TextureEntry) -> Image.Image:
        return entry.override if entry.override is not None else self.original_image(entry)

    def load_preview(self, entry: TextureEntry) -> None:
        """Fill entry.preview with a small copy of the original texture."""
        try:
            image = self.original_image(entry)
            image.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.LANCZOS)
            entry.preview = image
            entry.decode_error = ""
        except Exception as exc:
            entry.preview = None
            entry.decode_error = f"Could not decode ({entry.format_name}): {exc}"

    def render_image(self, entry: Optional[TextureEntry]) -> Optional[Image.Image]:
        """What the 3D preview should draw for this texture. None means the slot is empty,
        which a shader shows as plain white, the same as Unity does for a missing texture."""
        if entry is None or entry.removed:
            return None
        return self.current_image(entry)

    def current_preview(self, entry: TextureEntry) -> Optional[Image.Image]:
        if entry.removed and entry.preview is not None:
            faded = entry.preview.convert("RGBA")
            return Image.blend(faded, Image.new("RGBA", faded.size, (40, 42, 48, 255)), 0.72)
        if entry.override is None:
            return entry.preview
        image = entry.override.copy()
        if max(image.size) < 64:  # blank placeholder: keep it visible
            return image.resize((64, 64), Image.NEAREST)
        image.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.LANCZOS)
        return image

    # ------------------------------------------------------------- overrides

    def set_override(self, entry: TextureEntry, image: Image.Image, label: str, kind: str,
                     keep_size: bool = True) -> None:
        """Queue a replacement image. Nothing is written until save_as()."""
        image = image.convert("RGBA")
        # A texture that was blanked earlier is only a few pixels wide. Forcing a real
        # image down to that size would destroy it, so such slots take the imported size.
        if keep_size and min(entry.width, entry.height) >= 16:
            target = (entry.width, entry.height)
        else:
            # Block-compressed formats need dimensions in multiples of 4.
            target = (max(4, (image.width + 3) // 4 * 4), max(4, (image.height + 3) // 4 * 4))
        if image.size != target:
            image = image.resize(target, Image.LANCZOS)
        entry.override = image
        entry.override_label = label
        entry.override_kind = kind
        entry.removed = False

    def set_blank(self, entry: TextureEntry, white: bool = False) -> None:
        """Replace with a tiny flat texture (black/transparent switches a glow map off)."""
        colour = (255, 255, 255, 255) if white else (0, 0, 0, 0)
        entry.override = Image.new("RGBA", (4, 4), colour)
        entry.override_label = "Blank (white)" if white else "Blank (transparent black)"
        entry.override_kind = "blank"
        entry.removed = False

    def set_removed(self, entry: TextureEntry) -> None:
        """Take the texture out of the saved file. Every material slot, sprite or script field
        that pointed at it is left empty, so the model sees the texture as missing."""
        entry.override = None
        entry.override_label = "Removed from the file"
        entry.override_kind = "removed"
        entry.removed = True

    def clear_override(self, entry: TextureEntry) -> None:
        entry.override = None
        entry.override_label = ""
        entry.override_kind = ""
        entry.removed = False

    def set_override_from_file(self, entry: TextureEntry, file_path: str, keep_size: bool = True) -> None:
        with Image.open(file_path) as source:
            source.load()
            self.set_override(entry, source, os.path.basename(file_path), "file", keep_size)

    @property
    def modified_entries(self) -> List[TextureEntry]:
        return [entry for entry in self.textures if entry.modified]

    def match_by_file_name(self, file_path: str) -> Optional[TextureEntry]:
        """Find the texture a file is meant for, by comparing names without extensions."""
        stem = os.path.splitext(os.path.basename(file_path))[0].strip().lower()
        for entry in self.textures:
            if stem in (entry.name.strip().lower(), safe_file_stem(entry.name).lower()):
                return entry
        return None

    def export_names(self) -> Dict[TexKey, str]:
        """Unique PNG file names for every texture."""
        used: Dict[str, int] = {}
        names: Dict[TexKey, str] = {}
        for entry in self.textures:
            stem = safe_file_stem(entry.name)
            count = used.get(stem.lower(), 0)
            used[stem.lower()] = count + 1
            names[entry.key] = f"{stem}.png" if not count else f"{stem}_{count + 1}.png"
        return names

    # ------------------------------------------------------------------ save

    def save_as(self, out_path: str, compress: bool = False,
                progress: Optional[Callable[[str], None]] = None) -> str:
        """Write a copy of the avatar with all overrides applied. Returns a short report."""
        out_path = os.path.abspath(out_path)
        if os.path.exists(out_path) and os.path.samefile(out_path, self.path):
            raise ValueError("Choose a new file name. The original avatar is never overwritten.")

        def tell(message: str) -> None:
            if progress:
                progress(message)

        tell("Reading the original avatar…")
        env = UnityPy.load(self.path)  # fresh copy, so the loaded one stays pristine
        readers = {(o.assets_file.name, o.path_id): o for o in env.objects if o.type.name == "Texture2D"}

        modified = self.modified_entries
        replaced = [entry for entry in modified if not entry.removed]
        removed = [entry for entry in modified if entry.removed]
        for index, entry in enumerate(replaced, 1):
            tell(f"Encoding {entry.name} ({index}/{len(replaced)})…")
            reader = readers.get(entry.key)
            if reader is None:
                raise RuntimeError(f"Texture '{entry.name}' is no longer in the source file.")
            data = reader.read()
            write_texture(data, entry.override)
            data.save()

        notes: List[str] = []
        if removed:
            tell(f"Removing {len(removed)} texture(s)…")
            for entry in removed:
                if entry.key not in readers:
                    raise RuntimeError(f"Texture '{entry.name}' is no longer in the source file.")
            notes = remove_textures(env, [entry.key for entry in removed])

        tell("Packing the bundle…")
        bundle_file = env.file
        try:
            blob = bundle_file.save(packer="lz4" if compress else "none")
        except TypeError:  # not a bundle container: plain serialized file
            blob = bundle_file.save()

        tell("Writing the file…")
        temp_path = out_path + ".tmp"
        with open(temp_path, "wb") as handle:
            handle.write(blob)
        os.replace(temp_path, out_path)

        tell("Verifying the saved file…")
        problems = notes + self._verify(out_path, modified)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        changes = f"{len(replaced)} replaced"
        if removed:
            changes += f" and {len(removed)} removed"
        report = f"Saved {os.path.basename(out_path)} ({size_mb:.1f} MB) with {changes} texture(s)."
        if problems:
            report += "\nVerification problems:\n" + "\n".join(f"  - {p}" for p in problems)
        else:
            report += " The saved file was re-opened and every texture decodes correctly."
        return report

    def _verify(self, out_path: str, modified: List[TextureEntry]) -> List[str]:
        problems: List[str] = []
        try:
            env = UnityPy.load(out_path)
            readers = {(o.assets_file.name, o.path_id): o for o in env.objects if o.type.name == "Texture2D"}
        except Exception as exc:
            return [f"The saved file could not be re-opened: {exc}"]
        removed_keys = {entry.key for entry in modified if entry.removed}
        expected_count = len(self.textures) - len(removed_keys)
        if len(readers) != expected_count:
            problems.append(f"Expected {expected_count} textures in the saved file, found {len(readers)}.")
        for entry in modified:
            if entry.removed and entry.key in readers:
                problems.append(f"'{entry.name}' is still in the saved file.")
        if removed_keys:
            problems.extend(_dangling_references(env, removed_keys))
        expected = {entry.key: entry for entry in modified if entry.override is not None}
        for key, reader in readers.items():
            try:
                data = reader.read()
                image = data.image
                entry = expected.get(key)
                if entry is not None and image.size != entry.override.size:
                    problems.append(f"'{entry.name}' is {image.size}, expected {entry.override.size}.")
            except Exception as exc:
                problems.append(f"A texture failed to decode: {exc}")
        return problems

    # ---------------------------------------------------------------- report

    def summary(self) -> str:
        skin = sum(1 for e in self.textures if e.category == "skin")
        thumb = sum(1 for e in self.textures if e.category == "thumbnail")
        other = sum(1 for e in self.textures if e.category == "other")
        parts = [f"{len(self.textures)} textures", f"{skin} used by materials"]
        if thumb:
            parts.append(f"{thumb} thumbnail")
        parts.append(f"{other} unreferenced")
        if self.other_texture_objects:
            parts.append(f"{len(self.other_texture_objects)} non-2D (not editable)")
        return " · ".join(parts)

    def report(self) -> str:
        """Plain-text coverage report: every texture, every material slot, and what is left over."""
        lines = [f"File: {self.path}", self.summary(), ""]
        lines.append("TEXTURES")
        for entry in self.textures:
            state = ""
            if entry.removed:
                state = "  -> will be removed from the file"
            elif entry.modified:
                state = f"  -> replaced with {entry.override_label}"
            lines.append(f"  {entry.name}   [{entry.info_line}]{state}")
            if entry.is_thumbnail:
                lines.append("      avatar thumbnail")
            for usage in entry.usages:
                if usage.kind == "material":
                    lines.append(f"      {usage.role} ({usage.slot}) of material '{usage.owner}'")
                elif usage.kind == "sprite":
                    lines.append(f"      sprite '{usage.owner}'")
                else:
                    lines.append(f"      field '{usage.slot}' of script {usage.owner}")
            if not entry.usages and not entry.is_thumbnail:
                lines.append("      not referenced by anything")
            if entry.decode_error:
                lines.append(f"      ! {entry.decode_error}")
        lines.append("")
        lines.append("MATERIALS")
        for name, shader, filled, empty in self.material_slots:
            lines.append(f"  {name}   [shader: {shader or 'unknown'}]")
            for slot, texture in filled:
                lines.append(f"      {slot} = {texture}")
            if empty:
                lines.append(f"      empty slots: {', '.join(empty)}")
        if self.other_texture_objects:
            lines.append("")
            lines.append("OTHER TEXTURE OBJECTS (listed only, not editable)")
            lines.extend(f"  {item}" for item in self.other_texture_objects)
        return "\n".join(lines)


def _pointer_patterns(path_id: int) -> Tuple[bytes, bytes]:
    return struct.pack("<q", path_id), struct.pack(">q", path_id)


def _clear_pointers(node, path_ids: set) -> int:
    """Set every in-file object pointer to one of path_ids to null. Returns how many were cleared."""
    cleared = 0
    if isinstance(node, dict):
        if set(node.keys()) == {"m_FileID", "m_PathID"}:
            if not node["m_FileID"] and node["m_PathID"] in path_ids:
                node["m_PathID"] = 0
                return 1
            return 0
        for value in node.values():
            cleared += _clear_pointers(value, path_ids)
    elif isinstance(node, (list, tuple)):
        for value in node:
            cleared += _clear_pointers(value, path_ids)
    return cleared


def _trim_preload_table(tree: dict, path_ids: set) -> bool:
    """Drop removed objects from an AssetBundle's preload table and keep the index ranges valid."""
    table = tree.get("m_PreloadTable")
    if not isinstance(table, list):
        return False
    gone = [i for i, p in enumerate(table) if not p.get("m_FileID") and p.get("m_PathID") in path_ids]
    container = tree.get("m_Container") or []
    kept = [pair for pair in container
            if not (not pair[1]["asset"].get("m_FileID") and pair[1]["asset"].get("m_PathID") in path_ids)]
    if not gone and len(kept) == len(container):
        return False
    infos = [pair[1] for pair in kept]
    if isinstance(tree.get("m_MainAsset"), dict):
        infos.append(tree["m_MainAsset"])
    for index in reversed(gone):
        for info in infos:
            start, size = info.get("preloadIndex", 0), info.get("preloadSize", 0)
            if start > index:
                info["preloadIndex"] = start - 1
            elif start <= index < start + size:
                info["preloadSize"] = size - 1
        del table[index]
    tree["m_Container"] = kept
    return True


def remove_textures(env, keys: List[TexKey]) -> List[str]:
    """Delete texture objects from a loaded environment and empty every reference to them.

    Returns notes about references that could not be cleared (they are harmless: Unity
    treats a pointer to an object that is not there as an empty slot).
    """
    notes: List[str] = []
    by_file: Dict[str, set] = {}
    for file_name, path_id in keys:
        by_file.setdefault(file_name, set()).add(path_id)

    for assets_file in env.assets:
        path_ids = by_file.get(assets_file.name)
        if not path_ids:
            continue
        patterns = [pattern for path_id in path_ids for pattern in _pointer_patterns(path_id)]
        for obj in list(assets_file.objects.values()):
            if obj.path_id in path_ids:
                continue
            try:
                raw = bytes(obj.get_raw_data())
            except Exception:
                raw = None
            # Only objects whose bytes contain one of the ids can point at the texture.
            if raw is not None and not any(pattern in raw for pattern in patterns):
                continue
            try:
                tree = obj.read_typetree()
                if obj.type.name == "AssetBundle":
                    changed = _trim_preload_table(tree, path_ids)
                else:
                    changed = _clear_pointers(tree, path_ids) > 0
                if changed:
                    obj.save_typetree(tree)
            except Exception as exc:
                notes.append(f"A reference in a {obj.type.name} object could not be cleared ({exc}).")
        for path_id in path_ids:
            assets_file.objects.pop(path_id, None)
        if hasattr(assets_file, "mark_changed"):
            assets_file.mark_changed()
    return notes


def _dangling_references(env, keys: set) -> List[str]:
    """After a save: report anything that still points at a removed texture."""
    problems: List[str] = []
    by_file: Dict[str, set] = {}
    for file_name, path_id in keys:
        by_file.setdefault(file_name, set()).add(path_id)
    for assets_file in env.assets:
        path_ids = by_file.get(assets_file.name)
        if not path_ids:
            continue
        patterns = [pattern for path_id in path_ids for pattern in _pointer_patterns(path_id)]
        for obj in assets_file.objects.values():
            try:
                raw = bytes(obj.get_raw_data())
                if not any(pattern in raw for pattern in patterns):
                    continue
                tree = obj.read_typetree()
                hits = _clear_pointers(tree, path_ids)
                if hits:
                    problems.append(f"A {obj.type.name} object still points at a removed texture.")
            except Exception:
                continue
    return problems


def write_texture(data, image: Image.Image) -> None:
    """Encode an image into a Texture2D, keeping its format and a full mipmap chain.

    UnityPy's own setter writes a single mip level, which makes a texture shimmer
    when the avatar is small on screen. When the original had mipmaps they are
    rebuilt here down to 1x1, the way Unity stores them.
    """
    image = image.convert("RGBA")
    had_mips = int(getattr(data, "m_MipCount", 1) or 1) > 1
    data.set_image(image, target_format=data.m_TextureFormat, mipmap_count=1)
    if not had_mips or max(image.size) <= 4:
        return

    reader = getattr(data, "object_reader", None)
    platform = reader.platform if reader is not None else 0
    platform_blob = getattr(data, "m_PlatformBlob", None)

    chunks = [bytes(data.image_data)]
    level = image
    width, height = image.size
    mip_count = 1
    while width > 1 or height > 1:
        width, height = max(1, width // 2), max(1, height // 2)
        level = level.resize((width, height), Image.BOX)
        encoded, _ = Texture2DConverter.image_to_texture2d(level, data.m_TextureFormat, platform, platform_blob)
        chunks.append(bytes(encoded))
        mip_count += 1

    data.image_data = b"".join(chunks)
    data.m_CompleteImageSize = len(data.image_data)
    if getattr(data, "m_MipCount", None) is not None:
        data.m_MipCount = mip_count
    if getattr(data, "m_MipMap", None) is not None:
        data.m_MipMap = True
