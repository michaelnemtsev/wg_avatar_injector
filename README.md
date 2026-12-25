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

- **Make blank (transparent black)** replaces a texture with a tiny empty one. Use it to switch off a glow (emission) map.
- **Make blank (white)** is the equivalent for masks and tinted textures.
- **Remove from file** deletes the texture from the saved avatar. Every material slot, sprite or script field that pointed at it is left empty, so the model sees the texture as missing. The card is marked REMOVED until you save, and Revert brings it back.
- **Revert to original** discards the replacement or the removal.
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

### Removing a texture

Use this when the model is built to cope with a texture not being there. What an empty slot looks like depends on the shader: each slot has a default texture declared by its shader, and that default is used when nothing is assigned. Unity's Standard and VRM/MToon shaders default to white, so an empty base colour slot shows the material's tint on its own, and an empty emission slot on a material with emission switched on makes the whole material glow (use **Make blank (transparent black)** to switch a glow off instead). A custom shader can declare a transparent default and react to it, which is how the Hoggy hat shaders work (see below).

The 3D preview reads each shader's declared defaults from the file and draws empty slots accordingly.

### Hats and hair (Hoggy shaders)

The `Hoggy/Hat` and `Hoggy/Hair` shaders decide in their vertex stage what is visible:

- a hat is drawn only if its texture is painted (alpha of 0.5 or more) at the hat's on/off spot, and it steps aside when the texture of the hat that replaces it is painted;
- the hair is removed while either hat texture is painted, unless the "hide hat" expression raises the hair tint's alpha;
- parts marked with red vertex colour (the ushanka badge) have their transparent pixels cut away.

A compiled shader cannot be run outside Unity, so the preview reproduces these rules itself. Replacing, blanking, removing or reverting a hat texture updates the preview straight away: remove the ushanka texture and the cap appears, remove both and the hair comes back. A missing texture, a transparent one and a pointer to an object that is no longer in the file all count as "not painted".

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
- Replaced and removed textures leave their old pixel data in the file, so removing a texture does not make an uncompressed save much smaller.
