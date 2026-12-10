import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const stylesheet = document.createElement("link");
stylesheet.rel = "stylesheet";
stylesheet.href = new URL("./runtime_status.css", import.meta.url).href;
document.head.append(stylesheet);

function mountStatus(node) {
    if (node.telaRuntimePanel) return node.telaRuntimePanel;

    const card = document.createElement("section");
    card.className = "tela-runtime-card";
    card.dataset.state = "idle";
    card.innerHTML = `
        <strong data-role="title" role="status" aria-live="polite">Not checked</strong>
        <progress data-role="progress" aria-label="Runtime check progress" hidden></progress>
        <p data-role="phase" hidden></p>
        <p data-role="summary" hidden></p>
        <div data-role="download" hidden>
            <div class="tela-runtime-links">
                <a data-role="official" target="_blank" rel="noopener noreferrer">Download Tela</a>
            </div>
            <p data-role="instruction"></p>
            <code data-role="folder"></code>
        </div>`;
    const details = document.createElement("details");
    details.hidden = true;
    details.innerHTML = '<summary>Details</summary><pre data-role="details"></pre>';
    card.append(details);
    const panel = Object.fromEntries(
        Array.from(card.querySelectorAll("[data-role]"), item => [item.dataset.role, item])
    );
    panel.card = card;
    panel.diagnostic = details;
    node.telaRuntimePanel = panel;
    node.addDOMWidget("Tela runtime status", "tela-runtime-status", card, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => panel.download.hidden ? 115 : 225,
    });
    const [width, height] = node.computeSize();
    node.setSize([Math.max(345, width), height]);
    return panel;
}

function setState(node, state, title, details = "") {
    const panel = mountStatus(node);
    panel.card.dataset.state = state;
    panel.title.textContent = title;
    panel.progress.hidden = state !== "checking";
    panel.phase.hidden = state !== "checking" && state !== "error";
    panel.progress.removeAttribute("value");
    panel.phase.textContent = state === "error" ? details : "";
    panel.summary.hidden = true;
    panel.details.textContent = details;
    panel.diagnostic.hidden = !details || state === "error";
    panel.diagnostic.open = false;
    panel.download.hidden = true;
    return panel;
}

function showResult(node, result) {
    const panel = setState(node, result.runtime_ready ? "ready" : "missing",
        result.runtime_ready ? "Runtime ready" : "Runtime unavailable", result.status);
    if (result.summary || (!result.runtime_ready && !result.download)) {
        panel.summary.hidden = false;
        panel.summary.textContent = result.summary ?? result.status;
        if (!result.summary) panel.diagnostic.hidden = true;
    }
    if (result.build) {
        // A source build has no archive to place; show the repo and the command instead.
        const { repository, version, command, directory } = result.build;
        panel.download.hidden = false;
        panel.official.href = repository;
        panel.official.textContent = "Tela " + version + " source";
        panel.instruction.textContent = "Run " + command
            + " from this folder on the ComfyUI server, or set TELA_EXECUTABLE to an existing runtime.";
        panel.folder.textContent = directory;
    }
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

function showProgress(panel, event) {
    panel.phase.textContent = event.phase === "cuda"
        ? "Starting Tela and checking CUDA…"
        : "Checking runtime files on this ComfyUI server…";
}

async function readEvents(response, onProgress, onActivity) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    try {
        for (;;) {
            const {value, done} = await reader.read();
            if (done) break;
            onActivity();
            pending += decoder.decode(value, {stream: true});
            const lines = pending.split("\n");
            pending = lines.pop();
            for (const line of lines) {
                if (!line.trim()) continue;
                const event = JSON.parse(line);
                if (event.event === "error") throw new Error(event.status);
                if (event.event === "result") return event;
                if (event.event === "progress") onProgress(event);
            }
        }
        throw new Error("ComfyUI closed the check without returning a result.");
    } finally {
        await reader.cancel().catch(() => {});
    }
}

async function checkRuntime(node) {
    if (node.telaRuntimeChecking) return;
    node.telaRuntimeChecking = true;
    const controller = new AbortController();
    let timeout;
    const watch = () => {
        clearTimeout(timeout);
        timeout = setTimeout(() => controller.abort(), 35000);
    };
    try {
        const panel = setState(node, "checking", "Checking runtime");
        showProgress(panel, {phase: "runtime"});
        watch();
        const response = await api.fetchApi("/tela-spark/check-runtime", {method: "POST", signal: controller.signal});
        if (response.status === 404) {
            throw new Error("The check endpoint is unavailable. Restart ComfyUI after updating the plugin.");
        }
        if (!response.ok) {
            const data = await response.json().catch(() => null);
            throw new Error(data?.status ?? "Unexpected response from ComfyUI (HTTP " + response.status + ").");
        }
        const result = await readEvents(response, event => showProgress(panel, event), watch);
        showResult(node, result);
    } catch (error) {
        const reason = controller.signal.aborted ? "No response from ComfyUI within 35 seconds." : error.message ?? error;
        setState(node, "error", "Runtime check failed", String(reason));
    } finally {
        clearTimeout(timeout);
        node.telaRuntimeChecking = false;
        node.setDirtyCanvas(true, true);
    }
}

app.registerExtension({
    name: "Mie.TelaCheckRuntime",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "TelaSparkCheckRuntime") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const button = this.addWidget("button", "Check Runtime", null, () => checkRuntime(this), {serialize: false});
            button.serialize = false;
            mountStatus(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            onExecuted?.apply(this, arguments);
            if (this.telaRuntimeChecking) return;
            if (Array.isArray(output?.tela_runtime) && output.tela_runtime[0]) {
                showResult(this, output.tela_runtime[0]);
            } else if (Array.isArray(output?.text)) {
                const status = output.text.join("\n");
                showResult(this, { runtime_ready: status.startsWith("Runtime ready:"), status });
            }
        };
    },
});
