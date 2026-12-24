import os
from collections import Counter
import UnityPy
from PIL import Image

# ---- PROJECT CONFIG (edit rarely) ----
AVATAR_FOLDER = r"C:\Temp\Vtuber\avatar"
# TARGET_TEXTURE_FILES = {
#     "headtexture marathon": "arc1.png",
#     "hoodietexture": "elf4_body.jpg",
#     "marathon gadgets": "elf4_gadgets.jpg",
#     "marathon gadgets glow": "elf4_gadgets_glow.jpg",
#     "headtexture marathon glow": "elf4_headglow.jpg",
# }
# Set a value to None or "" to replace that texture with a 1x1 transparent image.

TARGET_TEXTURE_FILES = {
    "headtexture marathon": "general_head.png",
    "hoodietexture": "mistfall_body.png",
    "marathon gadgets": "elf4_gadgets.jpg",
    "marathon gadgets glow": None,
    "headtexture marathon glow": None,
}

# ---- PER-RUN CONFIG (edit per run) ----
INPUT_FILE_NAME = "marathon hogy_04(latest).vsfavatar"
OUTPUT_FILE_NAME = "mistfall_hoggy.vsfavatar"
COVER_FILE_NAME = "mistrall_cover.png"
# ---------------------------------------

# When True, only inspect/list contents and never write the output file.
DRY_RUN = False

input_file = os.path.join(AVATAR_FOLDER, INPUT_FILE_NAME)
output_file = os.path.join(AVATAR_FOLDER, OUTPUT_FILE_NAME)
cover_file = os.path.join(AVATAR_FOLDER, COVER_FILE_NAME) if COVER_FILE_NAME else None

COVER_NAME_HINTS = ("thumbnail", "cover")


def load_resized_image(file_path, width, height):
    with Image.open(file_path) as source_img:
        return source_img.convert("RGBA").resize((width, height), Image.LANCZOS)


def find_cover_texture(texture_objects):
    candidates = []
    for obj, data in texture_objects:
        name = (getattr(data, "m_Name", "") or "").strip().lower()
        container = (getattr(obj, "container", None) or "").strip().lower()
        haystack = f"{name} {container}"
        if any(hint in haystack for hint in COVER_NAME_HINTS):
            candidates.append((obj, data))
    return candidates[0] if candidates else None

print(f"UnityPy version: {getattr(UnityPy, '__version__', 'unknown')}")
print(f"Loading: {input_file}")
print(f"File size: {os.path.getsize(input_file):,} bytes\n")

env = UnityPy.load(input_file)

# ----- 1. Bundle structure -----
print("--- Bundle structure ---")
print(f"env.files keys ({len(env.files)}):")
for name in env.files:
    print(f"  - {name}")
print(f"env.assets count: {len(env.assets)}")
for a in env.assets:
    obj_count = len(getattr(a, 'objects', {}) or {})
    print(f"  - {getattr(a, 'name', '?')}  objects={obj_count}")
print()

# ----- 2. All objects grouped by type -----
all_objects = list(env.objects)
print(f"--- env.objects: {len(all_objects)} total ---")
type_counter = Counter(o.type.name for o in all_objects)
for tname, count in type_counter.most_common():
    print(f"  {count:4d} x {tname}")
print()

# ----- 3. Container paths (often where browsers get the displayed name) -----
container_items = list(env.container.items())
print(f"--- env.container: {len(container_items)} entries ---")
for path, obj in container_items:
    print(f"  [{obj.type.name:14s}] {path}")
print()

# ----- 4. Anything that looks like a texture -----
TEXTURE_LIKE = {"Texture2D", "Texture2DArray", "Cubemap", "Sprite", "RenderTexture"}
texture_like_objs = [o for o in all_objects if o.type.name in TEXTURE_LIKE]
print(f"--- Texture-like objects: {len(texture_like_objs)} ---")
target_names_set = set(TARGET_TEXTURE_FILES)
target_norms = [name.strip().lower() for name in TARGET_TEXTURE_FILES]
exact_matches = []
fuzzy_matches = []
readable_texture2d = []

for obj in texture_like_objs:
    try:
        data = obj.read()
    except Exception as e:
        print(f"  [{obj.type.name}] <read failed: {e}>")
        continue
    name = getattr(data, "m_Name", "") or ""
    width = getattr(data, "m_Width", "?")
    height = getattr(data, "m_Height", "?")
    fmt = getattr(data, "m_TextureFormat", "?")
    container = getattr(obj, "container", None) or ""
    if obj.type.name == "Texture2D":
        readable_texture2d.append((obj, data))

    is_exact = obj.type.name == "Texture2D" and name in target_names_set
    is_fuzzy = (
        obj.type.name == "Texture2D"
        and not is_exact
        and any(target_norm in name.strip().lower() for target_norm in target_norms)
    )
    marker = ""
    if is_exact:
        marker = "   <-- EXACT TARGET"
    elif is_fuzzy:
        marker = "   <-- fuzzy match"

    print(f"  [{obj.type.name:14s}] '{name}'  {width}x{height}  fmt={fmt}"
          f"  container='{container}'{marker}")

    if is_exact:
        exact_matches.append((obj, data))
    elif is_fuzzy:
        fuzzy_matches.append((obj, data))

matched_targets = exact_matches or fuzzy_matches
cover_target = find_cover_texture(readable_texture2d) if cover_file else None

print()

# ----- 5. Replace + save -----
missing_files = [
    texture_file_name
    for texture_file_name in TARGET_TEXTURE_FILES.values()
    if texture_file_name and not os.path.exists(os.path.join(AVATAR_FOLDER, texture_file_name))
]
if cover_file and not os.path.exists(cover_file):
    missing_files.append(COVER_FILE_NAME)

if missing_files:
    print("ERROR: Missing source image file(s):")
    for missing_file in missing_files:
        print(f"  - {missing_file}")
elif not matched_targets:
    print(f"ERROR: No Texture2D matched any of: {list(TARGET_TEXTURE_FILES)}")
    print("Tip: copy exact names from the list above into TARGET_TEXTURE_FILES.")
elif cover_file and not cover_target:
    print("ERROR: COVER_FILE_NAME is set, but no Texture2D with a cover/thumbnail name was found.")
elif DRY_RUN:
    print("DRY_RUN=True -> matched these textures but skipping write:")
    for _, data in matched_targets:
        texture_file_name = TARGET_TEXTURE_FILES.get(data.m_Name)
        action = texture_file_name if texture_file_name else "<1x1 transparent texture>"
        print(f"  - {data.m_Name} -> {action}")
    if cover_target:
        _, cover_data = cover_target
        print(f"  - {cover_data.m_Name} -> {COVER_FILE_NAME}")
else:
    replacement_count = len(matched_targets) + (1 if cover_target else 0)
    print(f"Replacing {replacement_count} texture(s)...")
    for _, data in matched_targets:
        texture_file_name = TARGET_TEXTURE_FILES[data.m_Name]
        if texture_file_name:
            new_texture = os.path.join(AVATAR_FOLDER, texture_file_name)
            print(f"  - Replacing '{data.m_Name}' with '{texture_file_name}'...")
            resized_img = load_resized_image(new_texture, data.m_Width, data.m_Height)
        else:
            print(f"  - Replacing '{data.m_Name}' with a 1x1 transparent texture...")
            resized_img = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        data.image = resized_img
        data.save()
    if cover_target:
        _, cover_data = cover_target
        print(f"  - Replacing cover '{cover_data.m_Name}' with '{COVER_FILE_NAME}'...")
        cover_data.image = load_resized_image(cover_file, cover_data.m_Width, cover_data.m_Height)
        cover_data.save()
    print("Textures replaced successfully!")

    with open(output_file, "wb") as f:
        f.write(env.file.save())
    print("Saved to:", output_file)
