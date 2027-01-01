"""Walk a saved workflow the way the editor does: the top level, then every subgraph definition.

A subgraph keeps its own nodes, links and groups. A link there is saved as a dict, and one that
leaves through a promoted input has origin -10 and the instance input's index as its slot.
"""


def subgraphs(workflow):
    """[(definition, instance node)] for every subgraph the workflow defines."""
    definitions = {subgraph["id"]: subgraph for subgraph in (workflow.get("definitions") or {}).get("subgraphs", [])}
    return [(definitions[node["type"]], node) for node in workflow.get("nodes", []) if node.get("type") in definitions]


def scopes(workflow):
    """(nodes, links, groups, subgraph) for the top level and each subgraph; links in the saved
    six-field form; the subgraph is None at the top level."""
    yield workflow.get("nodes", []), [tuple(link[:6]) for link in workflow.get("links", [])], workflow.get("groups", []), None
    for definition, _instance in subgraphs(workflow):
        links = [tuple(link[key] for key in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type"))
                 if isinstance(link, dict) else tuple(link[:6]) for link in definition.get("links", [])]
        yield definition.get("nodes", []), links, definition.get("groups", []), definition


def nodes(workflow):
    for scope_nodes, _links, _groups, _subgraph in scopes(workflow):
        yield from scope_nodes


def fed(workflow, scope_nodes, scope_links, subgraph, node, name):
    """The (source node, slot) feeding `node`'s input `name`, following a promoted input out to
    the top level; None when the input is not wired."""
    entry = next((entry for entry in node.get("inputs", []) if entry.get("name") == name), None)
    if entry is None or entry.get("link") is None:
        return None
    link = next(link for link in scope_links if link[0] == entry["link"])
    if subgraph is not None and str(link[1]) == "-10":
        instance = instance_of(workflow, subgraph)
        return fed(workflow, workflow["nodes"], [tuple(top[:6]) for top in workflow["links"]], None,
                   instance, instance["inputs"][link[2]]["name"])
    source = next(candidate for candidate in scope_nodes if str(candidate["id"]) == str(link[1]))
    if source["type"] == "TelaSparkGet":
        # The editor resolves the pair when the graph is queued; see set_source for where it looks.
        return set_source(workflow, source["widgets_values"][0], subgraph)
    definitions = {subgraph["id"]: subgraph for subgraph in (workflow.get("definitions") or {}).get("subgraphs", [])}
    if source["type"] in definitions:
        # A subgraph block: the value leaves through one of its outputs, fed by a node inside.
        return inside_output(workflow, definitions[source["type"]], link[2])
    return source, link[2]


def inside_output(workflow, definition, slot):
    """The (node, slot) inside `definition` that feeds its output `slot`; -20 is the output node."""
    for scope_nodes, scope_links, _groups, subgraph in scopes(workflow):
        if subgraph is definition:
            link = next(link for link in scope_links if str(link[3]) == "-20" and link[4] == slot)
            node = next(node for node in scope_nodes if str(node["id"]) == str(link[1]))
            return (node, link[2])


def set_source(workflow, name, subgraph):
    """The (source node, slot) feeding the Set node called `name`.

    The editor's Set/Get lookup (the pack's own nodes follow it) looks in the Get's own graph first, then in its ancestors. A Set in
    a sibling subgraph is invisible: its Get is left unlinked and the input vanishes from the prompt.
    This walks the Get's own graph and the top level, which are all of a shipped example's levels.
    """
    searched = sorted(scopes(workflow), key=lambda entry: entry[3] is not subgraph)
    for scope_nodes, scope_links, _groups, scope in searched:
        if scope is not subgraph and scope is not None:
            continue
        set_node = next((node for node in scope_nodes if node["type"] == "TelaSparkSet" and node["widgets_values"][0] == name), None)
        if set_node is not None:
            return fed(workflow, scope_nodes, scope_links, scope, set_node, set_node["inputs"][0]["name"])
    raise LookupError(f"no Set node named {name!r} in the Get's graph or the top level")


def title(instance, definition):
    """A block's title: its own when the save kept one, else its definition's name, which is what the
    editor shows and all it writes for a block nobody renamed."""
    return instance.get("title") or definition["name"]


def instance_of(workflow, definition):
    """The instance of `definition`: each shipped subgraph is placed once."""
    return next(instance for candidate, instance in subgraphs(workflow) if candidate is definition)


def fed_any(workflow, node, name):
    """`fed` for a node wherever it lives, top level or inside a subgraph."""
    for scope_nodes, scope_links, _groups, subgraph in scopes(workflow):
        if any(candidate is node for candidate in scope_nodes):
            return fed(workflow, scope_nodes, scope_links, subgraph, node, name)
    raise LookupError(f"node {node.get('title') or node.get('id')} is in no scope")


TITLE_BAR, BADGE = 30, 21
SETS_AND_GETS = ("TelaSparkSet", "TelaSparkGet")


def badged(node):
    """The editor draws a source badge above a Set, a Get, and every node of this pack."""
    return node["type"] in SETS_AND_GETS or node["type"].startswith("TelaSpark")


def drawn(node):
    """(x0, y0, x1, y1) of a node as the editor draws it: its title bar and badge included. A collapsed node
    is its title bar alone, `pos.y - 30` to `pos.y`, as wide as its title plus 60 px and never wider than
    its saved width. The title's own width is approximated at 6.6 px a character: the editor measured 5.6
    to 6.7 on the titles of the chain example, so a box can be some pixels off either way, and a layout
    that passes keeps margins wider than that."""
    x, y = node["pos"]
    if (node.get("flags") or {}).get("collapsed"):
        width, height = min(node["size"][0], 6.6 * len(node.get("title") or node["type"]) + 60), 0
    else:
        width, height = node["size"]
    return (x, y - TITLE_BAR - (BADGE if badged(node) else 0), x + width, y + height)
