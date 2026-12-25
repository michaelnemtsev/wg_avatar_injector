"""OpenGL drawing of an avatar scene: an interactive preview widget and an
off-screen renderer that produces the thumbnail image.

Only OpenGL 2.0 features are used (through Qt's own wrappers), so no extra
packages such as PyOpenGL are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from vsf_bundle import TexKey
from vsf_scene import VERTEX_FLOATS, Scene

GL_TRIANGLES = 0x0004
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44
GL_BLEND = 0x0BE2
GL_MULTISAMPLE = 0x809D
GL_FLOAT = 0x1406
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_ONE = 1
GL_LEQUAL = 0x0203

MAX_PREVIEW_TEXTURE = 2048

VERTEX_SHADER = """
#version 120
attribute vec3 a_pos;
attribute vec3 a_nrm;
attribute vec2 a_uv;
attribute float a_cut;
uniform mat4 u_mvp;
uniform mat4 u_view;
varying vec3 v_nrm;
varying vec3 v_vpos;
varying vec2 v_uv;
varying float v_cut;
void main() {
    v_uv = a_uv;
    v_cut = a_cut;
    v_nrm = mat3(u_view) * a_nrm;
    v_vpos = (u_view * vec4(a_pos, 1.0)).xyz;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 120
uniform sampler2D u_main;
uniform sampler2D u_emis;
uniform vec4 u_main_st;
uniform vec4 u_emis_st;
uniform vec4 u_color;
uniform vec3 u_emis_color;
uniform float u_cutoff;
uniform float u_opaque;
varying vec3 v_nrm;
varying vec3 v_vpos;
varying vec2 v_uv;
varying float v_cut;
void main() {
    vec4 texel = texture2D(u_main, v_uv * u_main_st.xy + u_main_st.zw);
    // Per-vertex cut-out: where v_cut is 1 the transparent pixels of the texture are dropped.
    if (texel.a < 0.5 * v_cut) discard;
    vec4 base = texel * u_color;
    if (u_cutoff >= 0.0 && base.a < u_cutoff) discard;
    vec3 n = normalize(v_nrm);
    vec3 v = normalize(-v_vpos);
    if (dot(n, v) < 0.0) n = -n;
    // Soft key light from the upper right of the camera plus a gentle fill.
    float key = dot(n, normalize(vec3(0.35, 0.55, 0.75))) * 0.5 + 0.5;
    float fill = dot(n, normalize(vec3(-0.6, 0.1, 0.5))) * 0.5 + 0.5;
    float light = 0.34 + 0.62 * key * key + 0.12 * fill;
    vec3 emission = texture2D(u_emis, v_uv * u_emis_st.xy + u_emis_st.zw).rgb * u_emis_color;
    gl_FragColor = vec4(base.rgb * light + emission, mix(base.a, 1.0, u_opaque));
}
"""


@dataclass
class OrbitCamera:
    target: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    yaw: float = math.radians(20.0)
    pitch: float = math.radians(4.0)
    distance: float = 3.0
    fov: float = 24.0
    radius: float = 1.0  # scene size, for clip planes

    def copy(self) -> "OrbitCamera":
        return OrbitCamera(self.target.copy(), self.yaw, self.pitch, self.distance, self.fov, self.radius)

    def eye(self) -> np.ndarray:
        direction = np.array([
            math.sin(self.yaw) * math.cos(self.pitch),
            math.sin(self.pitch),
            math.cos(self.yaw) * math.cos(self.pitch),
        ])
        return np.asarray(self.target, dtype=np.float64) + direction * self.distance

    def axes(self):
        eye = self.eye()
        forward = np.asarray(self.target, dtype=np.float64) - eye
        forward /= np.linalg.norm(forward) or 1.0
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right) or 1.0
        up = np.cross(right, forward)
        return eye, forward, right, up

    def view(self) -> np.ndarray:
        eye, forward, right, up = self.axes()
        matrix = np.identity(4)
        matrix[0, :3], matrix[1, :3], matrix[2, :3] = right, up, -forward
        matrix[:3, 3] = -matrix[:3, :3] @ eye
        return matrix

    def projection(self, aspect: float) -> np.ndarray:
        near = max(self.distance - self.radius * 2.5, self.radius * 0.01, 0.005)
        far = self.distance + self.radius * 2.5
        f = 1.0 / math.tan(math.radians(self.fov) / 2.0)
        matrix = np.zeros((4, 4))
        matrix[0, 0] = f / max(aspect, 1e-6)
        matrix[1, 1] = f
        matrix[2, 2] = (far + near) / (near - far)
        matrix[2, 3] = 2.0 * far * near / (near - far)
        matrix[3, 2] = -1.0
        return matrix


def _scene_radius(scene: Scene) -> float:
    return float(np.linalg.norm(scene.bounds_max - scene.bounds_min) / 2.0) or 1.0


def fit_camera(scene: Scene) -> OrbitCamera:
    """Whole model in view."""
    camera = OrbitCamera()
    camera.radius = _scene_radius(scene)
    camera.target = ((scene.bounds_min + scene.bounds_max) / 2.0).astype(np.float32)
    camera.distance = camera.radius / math.sin(math.radians(camera.fov) / 2.0) * 0.92
    return camera


def portrait_camera(scene: Scene) -> OrbitCamera:
    """Head-and-shoulders framing, similar to the thumbnail the VSeeFace SDK exports."""
    camera = OrbitCamera()
    camera.radius = _scene_radius(scene)
    low, high = scene.bounds_min, scene.bounds_max
    centre = (low + high) / 2.0
    if scene.head is None:
        full = fit_camera(scene)
        return full
    top = float(high[1])
    head_height = max(top - float(scene.head[1]), (top - float(low[1])) * 0.08)
    frame_top = top + head_height * 0.12
    frame_bottom = max(float(scene.head[1]) - head_height * 1.25, float(low[1]) - head_height * 0.05)
    frame = max(frame_top - frame_bottom, 1e-3)
    camera.target = np.array([scene.head[0], (frame_top + frame_bottom) / 2.0, centre[2]], dtype=np.float32)
    camera.distance = (frame / 2.0) / math.tan(math.radians(camera.fov) / 2.0)
    return camera


def pil_to_qimage(image: Image.Image) -> QtGui.QImage:
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimage = QtGui.QImage(data, image.width, image.height, image.width * 4, QtGui.QImage.Format_RGBA8888)
    return qimage.copy()  # detach from the Python buffer


def qimage_to_pil(qimage: QtGui.QImage) -> Image.Image:
    qimage = qimage.convertToFormat(QtGui.QImage.Format_RGBA8888)
    pointer = qimage.constBits()
    pointer.setsize(qimage.byteCount())
    return Image.frombuffer("RGBA", (qimage.width(), qimage.height()), bytes(pointer), "raw", "RGBA",
                            qimage.bytesPerLine(), 1).copy()


def _qmatrix(matrix: np.ndarray) -> QtGui.QMatrix4x4:
    return QtGui.QMatrix4x4(*[float(v) for v in np.asarray(matrix).reshape(16)])


class GLRenderer:
    """GPU resources for one scene in one OpenGL context. The context must be current for every call."""

    def __init__(self, context: QtGui.QOpenGLContext):
        profile = QtGui.QOpenGLVersionProfile()
        profile.setVersion(2, 0)
        self.gl = context.versionFunctions(profile)
        if self.gl is None:
            raise RuntimeError("OpenGL 2.0 is not available on this system.")
        self.gl.initializeOpenGLFunctions()

        self.program = QtGui.QOpenGLShaderProgram()
        ok = self.program.addShaderFromSourceCode(QtGui.QOpenGLShader.Vertex, VERTEX_SHADER)
        ok = ok and self.program.addShaderFromSourceCode(QtGui.QOpenGLShader.Fragment, FRAGMENT_SHADER)
        ok = ok and self.program.link()
        if not ok:
            raise RuntimeError("Preview shader failed to compile: " + self.program.log())

        self.scene: Optional[Scene] = None
        self._buffers: List[QtGui.QOpenGLBuffer] = []
        self._counts: List[int] = []
        self._textures: Dict[TexKey, QtGui.QOpenGLTexture] = {}
        # Unity's built-in default textures, shown where a material slot is empty.
        self._defaults = {
            name: self._make_texture(Image.new("RGBA", (1, 1), colour))
            for name, colour in (("white", (255, 255, 255, 255)), ("black", (0, 0, 0, 0)),
                                 ("gray", (128, 128, 128, 128)), ("bump", (128, 128, 255, 128)),
                                 ("red", (255, 0, 0, 0)))
        }
        self._white = self._defaults["white"]

    @staticmethod
    def _make_texture(image: Image.Image) -> QtGui.QOpenGLTexture:
        if max(image.size) > MAX_PREVIEW_TEXTURE:
            image = image.copy()
            image.thumbnail((MAX_PREVIEW_TEXTURE, MAX_PREVIEW_TEXTURE), Image.BILINEAR)
        texture = QtGui.QOpenGLTexture(pil_to_qimage(image).mirrored())
        texture.setMinificationFilter(QtGui.QOpenGLTexture.LinearMipMapLinear)
        texture.setMagnificationFilter(QtGui.QOpenGLTexture.Linear)
        texture.setWrapMode(QtGui.QOpenGLTexture.Repeat)
        return texture

    def set_scene(self, scene: Optional[Scene]) -> None:
        for buffer in self._buffers:
            buffer.destroy()
        self._buffers, self._counts = [], []
        self.scene = scene
        if scene is None:
            return
        for batch in scene.batches:
            buffer = QtGui.QOpenGLBuffer(QtGui.QOpenGLBuffer.VertexBuffer)
            buffer.create()
            buffer.bind()
            data = batch.vertices.tobytes()
            buffer.allocate(data, len(data))
            buffer.release()
            self._buffers.append(buffer)
            self._counts.append(len(batch.vertices))

    def update_batches(self, indices) -> None:
        """Re-upload batches whose vertices changed (an expression was toggled)."""
        if self.scene is None:
            return
        for index in indices:
            if 0 <= index < len(self._buffers):
                data = self.scene.batches[index].vertices.tobytes()
                buffer = self._buffers[index]
                buffer.bind()
                buffer.allocate(data, len(data))
                buffer.release()
                self._counts[index] = len(self.scene.batches[index].vertices)

    def set_texture(self, key: TexKey, image: Optional[Image.Image]) -> None:
        old = self._textures.pop(key, None)
        if old is not None:
            old.destroy()
        if image is not None:
            self._textures[key] = self._make_texture(image)

    def clear_textures(self) -> None:
        for texture in self._textures.values():
            texture.destroy()
        self._textures = {}

    def release(self) -> None:
        self.set_scene(None)
        self.clear_textures()
        for texture in self._defaults.values():
            texture.destroy()

    def render(self, width: int, height: int, camera: OrbitCamera, clear=(0.0, 0.0, 0.0, 0.0)) -> None:
        gl = self.gl
        gl.glViewport(0, 0, width, height)
        gl.glClearColor(*clear)
        gl.glDepthMask(True)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if self.scene is None or not self._buffers:
            return
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthFunc(GL_LEQUAL)
        gl.glDisable(GL_CULL_FACE)
        gl.glEnable(GL_MULTISAMPLE)

        view = camera.view()
        mvp = camera.projection(width / max(height, 1)) @ view
        program = self.program
        program.bind()
        program.setUniformValue("u_mvp", _qmatrix(mvp))
        program.setUniformValue("u_view", _qmatrix(view))
        program.setUniformValue("u_main", 0)
        program.setUniformValue("u_emis", 1)
        locations = [program.attributeLocation(name) for name in ("a_pos", "a_nrm", "a_uv", "a_cut")]

        def draw(transparent: bool) -> None:
            for index, batch in enumerate(self.scene.batches):
                material = self.scene.materials[batch.material]
                if material.mode == "hidden" or (material.mode == "transparent") != transparent:
                    continue
                if not self._counts[index]:
                    continue
                # An empty slot shows the default texture its shader declares, as in Unity.
                main = self._textures.get(material.main_tex) if material.main_tex else None
                if main is None:
                    main = self._defaults.get(material.main_default, self._white)
                emission = self._textures.get(material.emission_tex) if material.emission_tex else None
                if emission is None:
                    emission = self._defaults.get(material.emission_default, self._white)
                main.bind(0)
                emission.bind(1)
                program.setUniformValue("u_main_st", QtGui.QVector4D(*material.main_st))
                program.setUniformValue("u_emis_st", QtGui.QVector4D(*material.emission_st))
                program.setUniformValue("u_color", QtGui.QVector4D(*material.colour))
                program.setUniformValue("u_emis_color", QtGui.QVector3D(*material.emission_colour))
                program.setUniformValue("u_cutoff", float(material.cutoff if material.mode == "cutout" else -1.0))
                program.setUniformValue("u_opaque", 0.0 if transparent else 1.0)
                buffer = self._buffers[index]
                buffer.bind()
                for location, offset, size in zip(locations, (0, 12, 24, 32), (3, 3, 2, 1)):
                    if location >= 0:
                        program.enableAttributeArray(location)
                        program.setAttributeBuffer(location, GL_FLOAT, offset, size, VERTEX_FLOATS * 4)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._counts[index])
                buffer.release()

        gl.glDisable(GL_BLEND)
        draw(transparent=False)
        if any(m.mode == "transparent" for m in self.scene.materials):
            gl.glEnable(GL_BLEND)
            gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(False)
            draw(transparent=True)
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)
        for location in locations:
            if location >= 0:
                program.disableAttributeArray(location)
        program.release()


def render_offscreen(scene: Scene, image_for: Callable[[TexKey], Optional[Image.Image]], camera: OrbitCamera,
                     width: int, height: int, background: Optional[tuple] = None, samples: int = 8) -> Image.Image:
    """Render the scene to an image. background=None gives a transparent background.

    Must be called on the GUI thread while a QApplication exists.
    """
    surface_format = QtGui.QSurfaceFormat()
    surface_format.setDepthBufferSize(24)
    surface = QtGui.QOffscreenSurface()
    surface.setFormat(surface_format)
    surface.create()
    context = QtGui.QOpenGLContext()
    context.setFormat(surface_format)
    if not context.create() or not context.makeCurrent(surface):
        raise RuntimeError("Could not create an OpenGL context for the thumbnail render.")
    renderer = None
    try:
        renderer = GLRenderer(context)
        renderer.set_scene(scene)
        for key in scene.texture_keys():
            try:
                renderer.set_texture(key, image_for(key))
            except Exception:
                renderer.set_texture(key, None)
        fbo_format = QtGui.QOpenGLFramebufferObjectFormat()
        fbo_format.setAttachment(QtGui.QOpenGLFramebufferObject.CombinedDepthStencil)
        fbo_format.setSamples(samples)
        fbo = QtGui.QOpenGLFramebufferObject(width, height, fbo_format)
        if not fbo.isValid():
            fbo_format.setSamples(0)
            fbo = QtGui.QOpenGLFramebufferObject(width, height, fbo_format)
        fbo.bind()
        clear = (0.0, 0.0, 0.0, 0.0) if background is None else (
            background[0] / 255.0, background[1] / 255.0, background[2] / 255.0, 1.0)
        renderer.render(width, height, camera, clear)
        fbo.release()
        result = qimage_to_pil(fbo.toImage())
        del fbo
        return result
    finally:
        if renderer is not None:
            renderer.release()
        context.doneCurrent()


class PreviewWidget(QtWidgets.QOpenGLWidget):
    """Orbit view of the avatar. Left drag rotates, right or middle drag pans, the wheel zooms."""

    def __init__(self, parent=None):
        super().__init__(parent)
        surface_format = QtGui.QSurfaceFormat()
        surface_format.setDepthBufferSize(24)
        surface_format.setSamples(4)
        self.setFormat(surface_format)
        self.setMinimumSize(260, 260)
        self.camera = OrbitCamera()
        self.scene: Optional[Scene] = None
        self.message = "Open an avatar to see it here."
        self._renderer: Optional[GLRenderer] = None
        self._gl_error = ""
        self._scene_dirty = False
        self._pending_textures: Dict[TexKey, Optional[Image.Image]] = {}
        self._pending_batches: set = set()
        self._last_pos: Optional[QtCore.QPoint] = None
        self.background = (38, 41, 48)

    # ----------------------------------------------------------- public API

    def set_scene(self, scene: Optional[Scene], message: str = "") -> None:
        self.scene = scene
        self.message = message
        self._scene_dirty = True
        self._pending_textures = {}
        self._pending_batches = set()
        if scene is not None:
            self.camera = fit_camera(scene)
        self.update()

    def refresh_batches(self, indices) -> None:
        """Call after Scene.set_expressions() with the batch indices it returned."""
        self._pending_batches.update(indices)
        self.update()

    def set_texture(self, key: TexKey, image: Optional[Image.Image]) -> None:
        self._pending_textures[key] = image
        self.update()

    def view_fit(self) -> None:
        if self.scene is not None:
            self.camera = fit_camera(self.scene)
            self.update()

    def view_portrait(self) -> None:
        if self.scene is not None:
            self.camera = portrait_camera(self.scene)
            self.update()

    # --------------------------------------------------------------- OpenGL

    def initializeGL(self) -> None:
        try:
            self._renderer = GLRenderer(self.context())
            self.context().aboutToBeDestroyed.connect(self._cleanup)
        except Exception as exc:
            self._renderer = None
            self._gl_error = str(exc)
        self._scene_dirty = True

    def _cleanup(self) -> None:
        if self._renderer is not None:
            self.makeCurrent()
            self._renderer.release()
            self._renderer = None
            self.doneCurrent()

    def paintGL(self) -> None:
        ratio = self.devicePixelRatioF()
        width, height = int(self.width() * ratio), int(self.height() * ratio)
        if self._renderer is None:
            return
        if self._scene_dirty:
            self._renderer.clear_textures()
            self._renderer.set_scene(self.scene)
            self._scene_dirty = False
            self._pending_batches = set()
        if self._pending_batches:
            self._renderer.update_batches(sorted(self._pending_batches))
            self._pending_batches = set()
        for key, image in self._pending_textures.items():
            try:
                self._renderer.set_texture(key, image)
            except Exception:
                pass
        self._pending_textures = {}
        clear = (self.background[0] / 255.0, self.background[1] / 255.0, self.background[2] / 255.0, 1.0)
        self._renderer.render(width, height, self.camera, clear)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        text = self._gl_error and f"3D preview unavailable: {self._gl_error}" or (self.message if self.scene is None else "")
        if text:
            painter = QtGui.QPainter(self)
            painter.setPen(QtGui.QColor(170, 175, 185))
            painter.drawText(self.rect().adjusted(16, 16, -16, -16), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, text)
            painter.end()

    # ---------------------------------------------------------------- mouse

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.pos()

    def mouseReleaseEvent(self, event) -> None:
        self._last_pos = None

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None or self.scene is None:
            return
        delta = event.pos() - self._last_pos
        self._last_pos = event.pos()
        if event.buttons() & QtCore.Qt.LeftButton:
            self.camera.yaw -= delta.x() * 0.008
            self.camera.pitch = max(-1.5, min(1.5, self.camera.pitch + delta.y() * 0.008))
        elif event.buttons() & (QtCore.Qt.RightButton | QtCore.Qt.MiddleButton):
            _, _, right, up = self.camera.axes()
            scale = 2.0 * self.camera.distance * math.tan(math.radians(self.camera.fov) / 2.0) / max(self.height(), 1)
            self.camera.target = (np.asarray(self.camera.target, dtype=np.float64)
                                  - right * delta.x() * scale + up * delta.y() * scale).astype(np.float32)
        self.update()

    def wheelEvent(self, event) -> None:
        if self.scene is None:
            return
        steps = event.angleDelta().y() / 120.0
        self.camera.distance = max(self.camera.radius * 0.05, self.camera.distance * (0.88 ** steps))
        self.update()
