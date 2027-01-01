"""Minimal ComfyUI stubs so unit tests can import node modules outside ComfyUI."""
from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import sys
import types


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_tela_spark_test_pkg"


def load_plugin_module(name: str):
    install_comfy_stubs()
    if PACKAGE_NAME not in sys.modules:
        pkg = types.ModuleType(PACKAGE_NAME)
        pkg.__path__ = [str(ROOT)]
        pkg.__package__ = PACKAGE_NAME
        sys.modules[PACKAGE_NAME] = pkg
    full_name = f"{PACKAGE_NAME}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def install_comfy_stubs():
    if "comfy_api" in sys.modules:
        return

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda category: []
    folder_paths.get_full_path_or_raise = lambda category, name: name
    folder_paths.get_temp_directory = lambda: ""
    folder_paths.get_output_directory = lambda: str(ROOT / "output")
    folder_paths.get_folder_paths = lambda category: []

    def get_save_image_path(filename_prefix, output_dir):
        # Same contract as ComfyUI's: (folder, filename, counter, subfolder, prefix), folder created.
        subfolder, _, filename = filename_prefix.rpartition("/")
        folder = Path(output_dir) / subfolder if subfolder else Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        counter = sum(1 for existing in folder.iterdir() if existing.name.startswith(filename + "_")) + 1
        return str(folder), filename, counter, subfolder, filename_prefix

    folder_paths.get_save_image_path = get_save_image_path
    sys.modules.setdefault("folder_paths", folder_paths)

    comfy = types.ModuleType("comfy")
    model_management = types.ModuleType("comfy.model_management")
    model_management.throw_exception_if_processing_interrupted = lambda: None
    model_management.unload_all_models = lambda: None
    model_management.soft_empty_cache = lambda: None
    comfy.model_management = model_management
    comfy.sd = types.ModuleType("comfy.sd")
    comfy.sd.CLIPType = types.SimpleNamespace(MINIMAX="minimax")
    comfy.utils = types.ModuleType("comfy.utils")
    sys.modules.setdefault("comfy", comfy)
    sys.modules.setdefault("comfy.model_management", model_management)
    sys.modules.setdefault("comfy.sd", comfy.sd)
    sys.modules.setdefault("comfy.utils", comfy.utils)

    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=None)
    sys.modules.setdefault("server", server)

    if "safetensors" not in sys.modules:
        safetensors = types.ModuleType("safetensors")
        safetensors_torch = types.ModuleType("safetensors.torch")
        safetensors_torch.load_file = lambda path: {}
        safetensors_torch.save_file = lambda data, path: None
        safetensors.torch = safetensors_torch
        sys.modules["safetensors"] = safetensors
        sys.modules["safetensors.torch"] = safetensors_torch

    class _Port:
        @classmethod
        def Input(cls, name, **kwargs):
            # "type" is the port kind, so a test can tell a widget (Combo/Float/Int/String/Boolean)
            # from a socket (Image/Audio/Latent/...).
            return {"id": name, "type": cls.__name__, **kwargs}

        @classmethod
        def Output(cls, name="", **kwargs):
            return {"id": name, "type": cls.__name__, **kwargs}

    class _Autogrow(_Port):
        class _Template:
            """Mirrors io.Autogrow._AutogrowTemplate closely enough that plugin code may
            subclass TemplatePrefix and override _create_input, which is how nodes.py gives
            each grown socket its own display_name (Ref_Image_0, Ref_Image_1, ...).
            Children are attribute objects because the real io.Input is one."""

            def __init__(self, input, **kwargs):
                self.input = input
                self.cached_inputs = {}

            def _create_input(self, input, name):
                fields = dict(input) if isinstance(input, dict) else vars(input).copy()
                fields["id"] = name
                return types.SimpleNamespace(**fields)

        class TemplatePrefix(_Template):
            def __init__(self, input=None, prefix="", min=1, max=10, **kwargs):
                super().__init__(input or {})
                self.prefix = prefix
                self.min = min
                self.max = max
                self.names = [f"{prefix}{i}" for i in range(max)]
                for name in self.names:
                    self.cached_inputs[name] = self._create_input(self.input, name)

    @dataclass
    class Schema:
        node_id: str
        display_name: str = ""
        category: str = ""
        description: str = ""
        inputs: list = None
        outputs: list = None
        hidden: list = None
        is_output_node: bool = False
        is_deprecated: bool = False
        not_idempotent: bool = False

    class NodeOutput:
        def __init__(self, *args, ui=None, **kwargs):
            self.args = args
            self.ui = ui
            self.kwargs = kwargs

    class _ClassProperty:
        def __init__(self, fget):
            self.fget = fget

        def __get__(self, obj, owner):
            return self.fget(owner)

    class ComfyNode:
        hidden = types.SimpleNamespace(prompt=None, unique_id=None, extra_pnginfo=None)
        # ComfyUI caches schema fields on the node class, fills each in GET_SCHEMA only while it is
        # None, and reads it through a class property. In miniature here: a subclass inherits whatever
        # its base had filled and never refills it from its own schema unless it resets the caches.
        _RETURN_TYPES = _OUTPUT_IS_LIST = _CATEGORY = None

        @classmethod
        def GET_SCHEMA(cls):
            schema = cls.define_schema()
            if cls._RETURN_TYPES is None:
                cls._RETURN_TYPES = [port["type"] for port in schema.outputs]
                cls._OUTPUT_IS_LIST = [False] * len(schema.outputs)
                cls._CATEGORY = schema.category
            return schema

        @_ClassProperty
        def RETURN_TYPES(cls):
            if cls._RETURN_TYPES is None:
                cls.GET_SCHEMA()
            return cls._RETURN_TYPES

        @_ClassProperty
        def OUTPUT_IS_LIST(cls):
            if cls._OUTPUT_IS_LIST is None:
                cls.GET_SCHEMA()
            return cls._OUTPUT_IS_LIST

        @_ClassProperty
        def CATEGORY(cls):
            if cls._CATEGORY is None:
                cls.GET_SCHEMA()
            return cls._CATEGORY

    class ComfyExtension:
        async def on_load(self):
            pass

        async def get_node_list(self):
            return []

    def _port(kind):
        return type(kind, (_Port,), {})

    io_mod = types.SimpleNamespace(
        ComfyNode=ComfyNode,
        Schema=Schema,
        NodeOutput=NodeOutput,
        Custom=lambda name: _port(name),
        Combo=_port("Combo"),
        Float=_port("Float"),
        Int=_port("Int"),
        String=_port("String"),
        Boolean=_port("Boolean"),
        Image=_port("Image"),
        Video=_port("Video"),
        Audio=_port("Audio"),
        Latent=_port("Latent"),
        Conditioning=_port("Conditioning"),
        MultiType=_port("MultiType"),
        Autogrow=_Autogrow,
        Hidden=types.SimpleNamespace(prompt="prompt", unique_id="unique_id", extra_pnginfo="extra_pnginfo"),
    )
    ui_mod = types.SimpleNamespace(PreviewText=lambda text: {"text": (text,)})
    input_impl = types.SimpleNamespace(
        VideoFromFile=lambda path: ("file", path),
        VideoFromComponents=lambda comp: comp,
    )
    types_mod = types.SimpleNamespace(
        VideoContainer=types.SimpleNamespace(MP4="mp4"),
        VideoCodec=types.SimpleNamespace(AUTO="auto"),
        VideoComponents=lambda **kw: types.SimpleNamespace(**kw),
    )

    comfy_api = types.ModuleType("comfy_api")
    latest = types.ModuleType("comfy_api.latest")
    latest.ComfyExtension = ComfyExtension
    latest.io = io_mod
    latest.ui = ui_mod
    latest.InputImpl = input_impl
    latest.Types = types_mod
    comfy_api.latest = latest
    sys.modules.setdefault("comfy_api", comfy_api)
    sys.modules.setdefault("comfy_api.latest", latest)

    # Core Save Video, which MC: Save segment extends: the same schema shape and the same contract, a
    # `video` output and the UI result. The saving itself is ComfyUI's code, not this pack's.
    class SaveVideo(ComfyNode):
        @classmethod
        def define_schema(cls):
            return Schema(node_id="SaveVideo", display_name="Save Video", category="video",
                          inputs=[io_mod.Video.Input("video"),
                                  io_mod.String.Input("filename_prefix", default="video/ComfyUI"),
                                  {"id": "format", "type": "Combo"},
                                  {"id": "codec", "type": "Combo", "optional": True, "hidden": True}],
                          outputs=[io_mod.Video.Output("video")],
                          hidden=["prompt", "extra_pnginfo"], is_output_node=True)

        @classmethod
        def execute(cls, video, filename_prefix, format, codec=None):
            nodes_video.saved.append((video, filename_prefix, format, codec))
            return NodeOutput(video, ui={"images": ["saved"]})

    nodes_video = types.ModuleType("comfy_extras.nodes_video")
    nodes_video.SaveVideo = SaveVideo
    nodes_video.saved = []
    comfy_extras = types.ModuleType("comfy_extras")
    comfy_extras.nodes_video = nodes_video
    sys.modules.setdefault("comfy_extras", comfy_extras)
    sys.modules.setdefault("comfy_extras.nodes_video", nodes_video)
