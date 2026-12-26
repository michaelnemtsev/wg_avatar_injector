# WG Avatar Injector

A desktop tool for re-skinning VSeeFace avatars. Open a `.vsfavatar` file, see every 2D texture inside it, copy textures out to your image editor, bring the edited versions back, check the result on the 3D model, and save the avatar under a new name. The original file is never modified.

## Install and run

Requires Python 3.10 or newer on Windows.

```bash
pip install -r requirements.txt
python avatar_injector.py
```

You can also double-click `run.bat`, or pass an avatar on the command line:

```bash
python avatar_injector.py "C:\Temp\Vtuber\avatar\marathon hogy_04(latest).vsfavatar"
```

## Workflow

1. **Open avatar…** and pick a `.vsfavatar` file (or drop one on the window).
2. The left side lists every texture in the file, grouped into skin textures, the avatar thumbnail, and anything not referenced by a material. Each card shows the size, the format, and which material slot uses it. Hover a card for the full details, including the meshes it is applied to.
3. **Click a texture image to copy it to the clipboard**, then paste it into your editor.
4. Bring the edited image back in any of these ways:
   - **Paste** on the card, or Ctrl+V while the card is selected, to take the image from the clipboard.
   - **Import…** to pick an image file.
   - Drop an image file on the card.
   - **More > Edit in external app** writes the texture as a PNG, opens it in your default image editor, and re-imports it every time you save.
5. The 3D preview on the right updates straight away, so you can check seams and alignment before saving.
6. **Save as…** writes the modified avatar under a new name.

### Working with files instead of the clipboard

- **Export all…** writes every texture to a folder as PNG. Those files are watched, so saving over one of them replaces the texture in the tool without any further clicks.
- **Import folder…** replaces textures with the images in a folder, matched by file name (`hoodietexture.png` replaces the texture called `hoodietexture`). Dropping several image files on the window does the same.

File import is the safer route for textures that need transparency. Some editors drop the alpha channel when they copy to the clipboard.

### Other card actions (More menu)

- **Make transparent** keeps the texture in the file but saves it as a tiny, fully transparent image. Use it for a part you do not want to see (a hat, for example) or to switch off a glow (emission) map. The card is marked TRANSPARENT until you revert it.
- **Make blank (white)** replaces a texture with a tiny plain white one, which suits masks and tinted textures.
- **Revert to original** discards the replacement.
- **Export as PNG…** saves a single texture.

## 3D preview and thumbnail

The preview draws the model in the pose stored in the file, with base colour, emission, cutout and transparent materials. Drag to rotate, right-drag to pan, scroll to zoom. **Whole model** and **Portrait** reset the view.

The thumbnail stored inside the avatar is what the VSeeFace avatar picker shows. It is handled like this:

- With **Re-render the thumbnail from the 3D model when saving** ticked (the default), saving an avatar whose skin textures were replaced renders a new head-and-shoulders thumbnail, so the picker shows the new look.
- **Use this view as thumbnail** renders the preview exactly as you have framed it.
- You can also import or paste your own cover image on the thumbnail card. A thumbnail you set yourself is never replaced by the automatic render.

The preview is a simplified render. It ignores normal maps, toon shading ramps and outlines, so lighting will differ a little from VSeeFace.

### Expressions

Below the preview there is a toggle button for every expression (VRM blend shape clip) the avatar defines. Custom expressions, which are usually the ones bound to hotkeys in VSeeFace, come first and are shown in bold; the standard ones (Neutral, A, I, U, E, O, Blink, Joy and so on) follow. Several can be on at once, and **Reset** switches them all off.

Use them to see the model the way a hotkey would show it, for example with a visor or mask hidden so you can check the texture underneath. Hover a button to see which meshes and blend shapes it drives.

The toggles affect the preview and any thumbnail rendered from it, including the automatic one on save. They do not change the saved avatar: its expressions and hotkeys stay exactly as they were. Expressions that only drive an animation or bones (a dance, or eye look directions done with bones) have nothing to show and are listed as not previewable.

## How textures are resolved

Nothing is tied to particular texture names. For any avatar the tool:

- lists every `Texture2D` object in the bundle, keyed by its internal ID, so duplicate names are fine;
- reads every material and every texture slot on it, whatever the shader (Standard, VRM/MToon, UTS, lilToon and so on), and labels the common slots (base colour, emission, normal map, shade colour, matcap, rim, outline width);
- finds the thumbnail through the VRM meta data rather than by name;
- also checks sprites and script fields for texture references.

**Texture report** shows the full picture for the loaded file: every texture and where it is used, every material with its filled and empty slots, and anything that is left unreferenced. Use it to confirm nothing was missed on a new model.

When a texture is replaced, its format (DXT1, DXT5, BC7, RGBA32 and so on) is kept and the full mipmap chain is rebuilt. Formats that cannot be encoded are written as uncompressed RGBA.

### Making a texture transparent

Some models decide what to draw from the texture itself: a part is only rendered while its texture has something painted on it. To hide such a part, the texture has to stay in the file and be empty. Deleting it would leave the slot without a texture, and what the model shows then depends on the shader's default for that slot.

**Make transparent** does this. The texture object, its name and every material slot that points at it are left as they are. Only the pixels change, to a 4×4 image with an alpha of zero everywhere. A texture stored in a format without an alpha channel (DXT1, for instance) is written as DXT5 so the transparency is really in the file; the card shows the new format. After saving, the tool re-opens the file and checks that each of these textures decodes with no opaque pixels.

The original image is not kept in the saved file. To bring a part back later, open that file and import or paste a painted texture onto the same card, or start again from the original avatar.

### Hats and hair (Hoggy shaders)

The `Hoggy/Hat` and `Hoggy/Hair` shaders decide in their vertex stage what is visible:

- the cap is drawn only if its texture is painted (alpha of 0.5 or more) at the cap's on/off spot;
- the hair is removed while the cap texture is painted at that spot.

A compiled shader cannot be run outside Unity, so the preview reproduces these rules itself. Replacing or reverting the cap texture updates the preview straight away, and so does **Make transparent**: the cap disappears and the hair comes back. A transparent texture, an empty slot and a pointer to an object that is no longer in the file all count as "not painted".

These shaders have changed between exports. An earlier version had a second hat (the ushanka) that replaced the cap, a badge cut-out driven by vertex colour, and a "hide hat" expression that kept the hair through the tint's alpha. The preview applies each test only when the shader inside the loaded file declares the property that test uses, so files from both versions preview correctly. A change to the shader logic that keeps the same property names cannot be detected this way; if the preview and VSeeFace disagree after a shader edit, the rules in `vsf_scene.py` (`_vertex_rules`) need the same edit.

Other custom shaders are drawn as a plain lit, textured surface. The texture report marks them, so you know when the preview may differ from VSeeFace.

## Save options

- **Keep original texture sizes** (on by default) resizes each imported image to the size of the texture it replaces. Untick it to keep the resolution of the imported image, for example to move a 2048 texture up to 4096.
- **Compress saved file (LZ4)** makes the saved file much smaller. It is off by default because the uncompressed format is the one already proven to load in VSeeFace with these avatars. Try it on one avatar first.

After saving, the tool re-opens the new file and checks that every texture decodes.

## Files

| File | Purpose |
| --- | --- |
| `avatar_injector.py` | The application window |
| `vsf_bundle.py` | Loading the bundle, resolving textures, encoding and saving |
| `vsf_scene.py` | Extracting meshes, bones and materials for the 3D preview |
| `gl_render.py` | OpenGL preview widget and thumbnail renderer |
| `p_replace2.py` | The earlier script with hard-coded names, kept for reference |

## Known limits

- Only 2D textures can be edited. Cubemaps and texture arrays are listed but left alone.
- An avatar without a thumbnail texture cannot be given one.
- Replaced textures leave their old pixel data in the file, so making a texture transparent does not make an uncompressed save much smaller.
