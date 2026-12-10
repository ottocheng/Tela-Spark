import { app } from "../../scripts/app.js";

const SAMPLERS = new Set(["TelaSparkFL2VASampler", "TelaSparkRef2VASampler"]);
// ComfyUI hides widgets flagged `advanced` unless this is on.
const SHOW_ADVANCED = "Comfy.Node.AlwaysShowAdvancedWidgets";
const TELA_WEIGHT_NODES = new Set([
    ...SAMPLERS, "TelaSparkH3Sampler", "TelaSparkPikaLatent", "TelaSparkRefineLatent",
    "TelaSparkRender", "TelaSparkAddLoRA",
]);
const TELA_WEIGHTS = new Set(["checkpoint", "text_encoder", "video_vae", "audio_vae", "lora"]);
const canonicalPath = (value) => value.replaceAll(String.fromCharCode(92), "/");
const LEGACY_CONTROLS = [
    "start_from", "video_shift", "checkpoint", "prompt", "sampler", "steps", "denoise", "seed",
    "control_after_generate", "vram_budget",
];
const CONTROLS = [
    "checkpoint", "text_encoder", "video_vae", "audio_vae", "start_from", "sampler", "steps",
    "denoise", "seed", "control_after_generate", "vram_budget", "video_shift", "prompt",
];
const WEIGHT_PLACEHOLDERS = {
    text_encoder: "(select a text encoder file)",
    video_vae: "(select a VAE file)",
    audio_vae: "(select a VAE file)",
};

app.registerExtension({
    name: "Mie.TelaSamplerSteps",
    afterConfigureGraph() {
        const nodes = app.graph?._nodes ?? [];
        if (!nodes.some((node) => TELA_WEIGHT_NODES.has(node.type))) return;

        for (const node of nodes) {
            const isTela = TELA_WEIGHT_NODES.has(node.type);
            if (!isTela && node.type !== "LatentUpscaleModelLoader") continue;
            for (const widget of node.widgets ?? []) {
                if (isTela ? !TELA_WEIGHTS.has(widget.name) : widget.name !== "model_name") continue;
                const options = widget.options?.values;
                const value = widget.value;
                if (typeof value !== "string" || !Array.isArray(options) || options.includes(value)) continue;
                const wanted = canonicalPath(value);
                const matches = options.filter((option) => typeof option === "string" && canonicalPath(option) === wanted);
                if (matches.length === 1) widget.value = matches[0];
            }
        }
    },
    beforeConfigureGraph(graphData) {
        for (const node of graphData.nodes ?? []) {
            if (!SAMPLERS.has(node.type) || !Array.isArray(node.widgets_values)) continue;
            if (!["empty latent", "input latent"].includes(node.widgets_values[0])) continue;

            // The earliest weight widgets stored Text Encoder ahead of the two optional VAEs.
            const textSlot = node.inputs?.findIndex((slot) => slot.name === "text_encoder") ?? -1;
            const videoSlot = node.inputs?.findIndex((slot) => slot.name === "video_vae") ?? -1;
            const weights = textSlot >= 0 && videoSlot > textSlot
                ? ["text_encoder", "video_vae", "audio_vae"]
                : ["video_vae", "audio_vae", "text_encoder"];
            const previousOrder = [...LEGACY_CONTROLS, ...weights];
            const values = Object.fromEntries(previousOrder.map((name, index) => [name, node.widgets_values[index]]));
            for (const [name, placeholder] of Object.entries(WEIGHT_PLACEHOLDERS)) {
                if (values[name] == null || values[name] === "auto") values[name] = placeholder;
            }
            node.widgets_values = CONTROLS.map((name) => values[name]);
            if (node.widgets_values_named) node.widgets_values_named = values;
        }
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!SAMPLERS.has(nodeData.name)) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);

            const syncSteps = () => {
                this.setDirtyCanvas?.(true, true);
            };

            // ComfyUI does not draw widgets flagged `advanced` unless SHOW_ADVANCED is on, but
            // LiteGraph's computeSize() still reserves a row for every one of them. Both samplers
            // carry 18, so the node was drawn far taller than its visible content — 444 px of empty
            // box on Ref2VA, 432 on FL2VA. Size to what is actually drawn.
            const baseComputeSize = this.computeSize;
            this.computeSize = function (out) {
                const advanced = (this.widgets ?? []).filter((widget) => widget.advanced);
                const shown = app.ui.settings.getSettingValue(SHOW_ADVANCED);
                if (shown || !advanced.length) return baseComputeSize.call(this, out);
                const was = advanced.map((widget) => widget.hidden);
                advanced.forEach((widget) => { widget.hidden = true; });
                try {
                    return baseComputeSize.call(this, out);
                } finally {
                    advanced.forEach((widget, i) => { widget.hidden = was[i]; });
                }
            };

            // A saved height larger than the node needs survives loading, because ComfyUI keeps the
            // bigger of the saved and the computed size. Shrink to fit, but never grow: a user who
            // deliberately made the node small keeps it that way.
            const onConfigure = this.onConfigure;
            this.onConfigure = function (...config) {
                const configureResult = onConfigure?.apply(this, config);
                const natural = this.computeSize();
                if (natural && this.size[1] > natural[1] + 1) this.size[1] = natural[1];
                syncSteps();
                return configureResult;
            };

            const sampler = this.widgets?.find((widget) => widget.name === "sampler");
            const steps = this.widgets?.find((widget) => widget.name === "steps");
            const denoise = this.widgets?.find((widget) => widget.name === "denoise");
            if (!sampler || !steps) {
                syncSteps();
                return result;
            }

            const onSamplerChange = sampler.callback;
            sampler.callback = function (...values) {
                const callbackResult = onSamplerChange?.apply(this, values);
                syncSteps();
                return callbackResult;
            };

            syncSteps();
            return result;
        };
    },
});
