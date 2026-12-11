"""The Mermaid graph of a grasp-hold diagnosis (after milkexp/carton_run.py)."""

from coraplex.datastructures.enums import GraspOutcome
from coraplex.robot_plans.actions.base import Action
from krrood.parametrization.causal_relation import OutcomeEndpoint


def mermaid_of(diagnosis) -> str:
    """
    The run causal graph and the declared causes of the object being held, with this
    run's values, as a Mermaid flowchart.
    """
    ids = {}
    lines = ["flowchart LR"]
    edges = []

    def node(key, label, shape="box"):
        if key not in ids:
            ids[key] = f"n{len(ids)}"
            label = label.replace('"', "'")
            open_, close = {"box": ('["', '"]'), "round": ('("', '")'), "stadium": ('(["', '"])'), "hex": ('{{"', '"}}')}[shape]
            lines.append(f"    {ids[key]}{open_}{label}{close}")
        return ids[key]

    held_object = str(diagnosis.grasp.grasp_candidate.graspable.name.name) if diagnosis.grasp else "object"
    failure = node("failure", "Failure: " + diagnosis.what_happened(held_object=held_object), "hex")
    lines.append('    subgraph run["Run causal graph: which step caused it"]')
    origin = node(diagnosis.origin_run.node, f"{diagnosis.origin_run.node.name} (watches the fingers)", "round")
    edges.append(f"    {origin} -- saw --> {failure}")
    closing_step = diagnosis.not_held.still_grasping.closing_step
    for root in diagnosis.root_causes:
        for edge in root.edges_to_origin:
            label = ("closing step of " + diagnosis.grasp.name) if edge.cause.node is closing_step and diagnosis.grasp else edge.cause.node.name
            cause = node(edge.cause.node, f"{label} (ticks {edge.cause.start_tick}-{edge.cause.last_tick})", "round")
            effect = node(edge.effect.node, edge.effect.node.name, "round")
            edges.append(f"    {cause} -- {edge.describe_relation()} --> {effect}")
            child = edge.cause.node
            for ancestor in child.path:
                if isinstance(ancestor, Action):
                    parent = node(ancestor, ancestor.name, "round")
                    edges.append(f"    {parent} -. contains .-> {ids[child]}")
                    child = ancestor
                    if diagnosis.grasp is not None and ancestor is diagnosis.grasp.parent_node:
                        break
    if diagnosis.running_action_run is not None:
        running = node(diagnosis.running_action_run.node, f"{diagnosis.running_action_run.node.name} (running when it happened)", "round")
        edges.append(f"    {running} -. during .-> {failure}")
    lines.append("    end")
    lines.append('    subgraph declared["Declared causal graph: what decides whether it is held, this run\'s values"]')
    held = node("held", GraspOutcome.OBJECT_HELD.value.replace("_", " "), "stadium")
    for cause in diagnosis.declared_causes:
        cause_id = node(cause.endpoint, str(cause))
        for effect in cause.effects:
            effect_id = held if isinstance(effect, OutcomeEndpoint) else node(effect, effect.name)
            edges.append(f"    {cause_id} --> {effect_id}")
    lines.append("    end")
    edges.append(f"    {held} -. watched by .-> {origin}")
    return "\n".join(lines + edges)
