import { app } from "../../scripts/app.js";

// Set and Get pass a value by name instead of a wire. A Get takes its value from the Set of the same name
// in its own graph, or in the graph that contains the subgraph it is in, and so on up to the root: a Set
// on the front page is visible inside every clip, a Set inside one clip is not visible in another. Both
// exist only in the browser: before a prompt is sent the editor replaces each Get with the node behind
// its Set, so neither reaches the server.
const SET = "TelaSparkSet";
const GET = "TelaSparkGet";
const DEFINITIONS = [
    [SET, "Set", "Names a value for the Get nodes of the same name, in this graph or in any subgraph it contains."],
    [GET, "Get", "Takes the value of the Set node of the same name: in this graph first, then in the graphs that contain it."],
];
const nodesOf = (graph) => graph._nodes ?? graph.nodes;
const rootOf = (graph) => graph.rootGraph ?? graph;
const everyNode = (root) => [root, ...root.subgraphs.values()].flatMap(nodesOf);

const definition = ([name, display_name, description]) => ({
    name, display_name, description, category: "Tela-Spark", python_module: "custom_nodes.Tela-Spark",
    input: { required: {}, optional: {} }, output: [], output_name: [], output_is_list: [], output_node: false,
});

// The graphs a Get searches: its own, then each graph that contains the subgraph it is in, up to the root.
function scopes(graph) {
    const chain = [graph];
    const root = rootOf(graph);
    for (let current = graph; current !== root;) {
        const parent = [root, ...root.subgraphs.values()].find((candidate) => nodesOf(candidate).some((node) => node.subgraph === current));
        if (!parent) break;
        chain.push(parent);
        current = parent;
    }
    return chain;
}

function setNamed(graphs, name) {
    for (const graph of graphs) {
        const found = nodesOf(graph).find((node) => node.type === SET && node.widgets[0].value === name);
        if (found) return found;
    }
    return null;
}

// What feeds a Set's input: the node and output slot a Get stands in for. A link from the block's
// input slot has no node behind it here; the editor follows that one per instance of the block
// (TelaGet.getInputLink).
function behind(set) {
    const input = set.inputs.find((slot) => slot.link != null);
    const link = input && set.graph.links.get(input.link);
    const node = link && !link.originIsIoNode && set.graph.getNodeById(link.origin_id);
    return node ? { node, slot: link.origin_slot } : undefined;
}

function syncTypes(root) {
    for (const node of everyNode(root)) {
        if (node.type === GET) node.syncType();
    }
}

class TelaSet extends LiteGraph.LGraphNode {
    constructor() {
        super("Set");
        this.isVirtualNode = true;
        this.serialize_widgets = true;
        this.previousName = "";
        const name = this.addWidget("text", "Constant", "", (value) => {
            this.title = value ? `Set_${value}` : "Set";
            name.value = value;
            if (this.graph) this.renameReaders(this.previousName, value);
            this.previousName = value;
        });
        this.addInput("value", "*");
    }

    onConfigure() {
        this.previousName = this.widgets[0].value;
    }

    // The Gets that read this Set under its old name take the new one with it, so renaming a Set on the
    // front page does not cut off the clips that read it.
    renameReaders(from, to) {
        if (from === to) return;
        // They are found while the Set goes by its old name again, which is what a Get's lookup compares.
        const now = this.widgets[0].value;
        this.widgets[0].value = from;
        const readers = everyNode(rootOf(this.graph)).filter((node) => node.type === GET && node.widgets[0].value === from && node.set() === this);
        this.widgets[0].value = now;
        for (const get of readers) {
            get.widgets[0].value = to;
            if (get.title === `Get ${from}` || get.title === `Get_${from}`) get.title = get.title.replace(from, to);
        }
        syncTypes(rootOf(this.graph));
    }

    onConnectionsChange() {
        if (!this.graph) return;
        // The editor leaves a "*" input untyped, so the Set takes the type of what feeds it: a node's
        // output, or its block's input slot. Unlinked it is "*" again. That types each of its Gets.
        const input = this.inputs.find((slot) => slot.link != null);
        const link = input && this.graph.links.get(input.link);
        const source = link && !link.originIsIoNode && this.graph.getNodeById(link.origin_id);
        if (source) this.inputs[0].type = source.outputs[link.origin_slot].type;
        else if (link) this.inputs[0].type = this.graph.inputs[link.origin_slot].type;
        else if (!input) this.inputs[0].type = "*";
        syncTypes(rootOf(this.graph));
    }
}

class TelaGet extends LiteGraph.LGraphNode {
    constructor() {
        super("Get");
        this.isVirtualNode = true;
        this.serialize_widgets = true;
        const name = this.addWidget("text", "Constant", "", (value) => {
            this.title = value ? `Get ${value}` : "Get";
            name.value = value;
            this.syncType();
        });
        this.addOutput("value", "*");
    }

    // The editor asks here when resolveVirtualOutput has nothing. Fed from this block's input slot,
    // the Set's link is what it can follow for each instance of the block on its own.
    getInputLink() {
        const set = this.graph && this.set();
        const input = set && set.graph === this.graph && set.inputs.find((slot) => slot.link != null);
        return input ? set.graph.links.get(input.link) : null;
    }

    set() {
        return setNamed(scopes(this.graph), this.widgets[0].value);
    }

    syncType() {
        const set = this.graph && this.set();
        if (this.outputs[0]) this.outputs[0].type = set ? set.inputs[0].type : "*";
    }

    resolveVirtualOutput() {
        const set = this.graph && this.set();
        return set ? behind(set) : undefined;
    }
}

app.registerExtension({
    name: "TelaSpark.SetGet",
    // Both nodes exist only in the browser, so the pack supplies their definitions itself: the module is
    // what the editor shows as a node's source. They go in with the server's definitions at boot, and
    // again on every refresh of the node definitions, where the editor would otherwise file them under
    // its placeholder for browser-only types, "custom_nodes.frontend_only".
    addCustomNodeDefs(defs) {
        for (const row of DEFINITIONS) defs[row[0]] = definition(row);
    },
    beforeRegisterVueAppNodeDefs(defs) {
        for (const def of defs) {
            const row = DEFINITIONS.find(([name]) => name === def.name);
            if (row) Object.assign(def, definition(row));
        }
    },
    async setup() {
        LiteGraph.registerNodeType(SET, TelaSet);
        LiteGraph.registerNodeType(GET, TelaGet);
    },
    // Links are resolved after every node is configured, so a Get's type is synced once the graph is whole.
    // The editor hands the hook (missing types, app, { graph }): with several workflows open, app.graph is
    // another tab's.
    afterConfigureGraph(_missing, _app, { graph }) {
        syncTypes(rootOf(graph));
    },
});
