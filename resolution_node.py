"""Resolution presets for the Tela-Spark workflows.

One dropdown replaces the two ResolutionSelector widgets (aspect_ratio + megapixels). Each preset
reports the frame size pass 1 samples at, whether the in-session second pass (upscaling) is on, and
that second pass's frame size.

The 768P presets leave upscaling off and repeat their own size for the second pass. The 2K presets
keep pass 1 at the 768P size of the same aspect ratio so the first pass stays cheap; the engine
upscales pass 1's latent to the 2K size and samples it again in the same session.
"""
from comfy_api.latest import io

# option -> (width, height, upscaling, upscaling_width, upscaling_height)
# width/height is the frame size pass 1 samples at; upscaling_width/height is the second pass's size.
RESOLUTION_PRESETS = {
    "16:9 (768P) - 1344 x 768": (1344, 768, False, 1344, 768),
    "9:16 (768P) - 768 x 1344": (768, 1344, False, 768, 1344),
    "1:1 (768P) - 768 x 768": (768, 768, False, 768, 768),
    "16:9 (2K) - 1920 x 1088": (1344, 768, True, 1920, 1088),
    "9:16 (2K) - 1088 x 1920": (768, 1344, True, 1088, 1920),
}
DEFAULT_PRESET = "16:9 (768P) - 1344 x 768"


class TelaResolution(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkResolution",
            display_name="Tela-Spark Resolution",
            category="Tela-Spark",
            description="Pick one of the standard Tela-Spark render sizes and report the pass-1 "
                        "frame size plus the sampler's upscaling size.",
            inputs=[
                io.Combo.Input("preset", options=list(RESOLUTION_PRESETS),
                               default=DEFAULT_PRESET,
                               tooltip="768P presets render one pass; 2K presets enable the "
                                       "sampler's upscaling second pass."),
            ],
            outputs=[
                io.Int.Output("width",
                              tooltip="Frame size pass 1 samples at — wire to Empty MiniMax H3 AV Latent"),
                io.Int.Output("height",
                              tooltip="Frame size pass 1 samples at — wire to Empty MiniMax H3 AV Latent"),
                io.Boolean.Output("upscaling",
                                  tooltip="True for the two 2K presets — wire to the sampler's upscaling"),
                io.Int.Output("upscaling_width",
                              tooltip="Second-pass frame size — wire to the sampler's upscaling_width"),
                io.Int.Output("upscaling_height",
                              tooltip="Second-pass frame size — wire to the sampler's upscaling_height"),
            ],
        )

    @classmethod
    def execute(cls, preset):
        width, height, upscaling, upscaling_width, upscaling_height = RESOLUTION_PRESETS[preset]
        return io.NodeOutput(width, height, upscaling, upscaling_width, upscaling_height)
