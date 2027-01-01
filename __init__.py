from comfy_api.latest import ComfyExtension

from .motion_context_node import (TelaMotionContextCanvasLatent, TelaMotionContextMask,
                                  TelaMotionContextSaveLatent, TelaMotionContextSaveSegment,
                                  TelaMotionContextTrim)
from .nodes import TelaAddLoRA
from .resolution_node import TelaResolution
from .runtime_node import TelaCheckRuntime, register_routes
from .sampler_node import TelaFL2VASampler, TelaRef2VASampler

WEB_DIRECTORY = "./js"


class TelaExtension(ComfyExtension):
    async def on_load(self):
        register_routes()

    async def get_node_list(self):
        return [TelaFL2VASampler, TelaRef2VASampler, TelaCheckRuntime, TelaAddLoRA,
                TelaResolution,
                TelaMotionContextCanvasLatent, TelaMotionContextMask, TelaMotionContextTrim,
                TelaMotionContextSaveLatent, TelaMotionContextSaveSegment]


async def comfy_entrypoint():
    return TelaExtension()
