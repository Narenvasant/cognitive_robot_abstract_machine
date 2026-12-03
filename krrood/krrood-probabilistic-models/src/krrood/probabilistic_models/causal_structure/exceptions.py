"""
What can go wrong reading a causal graph or choosing an adjustment set from it.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from enum import StrEnum
from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from krrood.probabilistic_models.causal_structure.graph import GraphEdge, GraphNode
    from krrood.probabilistic_models.causal_structure.learning import KnowledgeKind
    from krrood.probabilistic_models.causal_structure.identification import (
        AdjustmentSet,
        InvalidAdjustmentReason,
    )

# %% reading a graph


@dataclass
class UnknownGraphNode(ProbabilisticModelException):
    """
    Raised when a graph is asked for a node it does not have.
    """

    name: str
    """
    The name asked for.
    """

    known_names: list[str]
    """
    The names of the graph's nodes.
    """

    def error_message(self) -> str:
        return (
            f"The graph has no node named '{self.name}'. Its nodes: {self.known_names}."
        )

    def suggest_correction(self) -> str:
        return "Name a node by the name of its variable."


@dataclass
class NotAPartAttribute(ProbabilisticModelException):
    """
    Raised when a node that does not stand for an attribute of a collection's parts is
    asked for the variable of one part.
    """

    node: GraphNode
    """
    The node asked.
    """

    def error_message(self) -> str:
        return (
            f"The node '{self.node.variable.name}' is a {self.node.level} node, not an "
            f"attribute of a collection's parts."
        )

    def suggest_correction(self) -> str:
        return "Ask a part attribute node for the variable of one part."


@dataclass(kw_only=True)
class NotADirectedEdge(ProbabilisticModelException):
    """
    Raised when an edge that is not directed is asked for its parent or its child.
    """

    edge: GraphEdge
    """
    The edge asked.
    """

    def error_message(self) -> str:
        return f"The edge {self.edge} is not directed, so it has no parent or child."

    def suggest_correction(self) -> str:
        return "Ask only an edge whose is_directed holds for its parent or child."


@dataclass(kw_only=True)
class NotAnEndOfTheEdge(ProbabilisticModelException):
    """
    Raised when an edge is asked about a node at neither of its ends.
    """

    node: GraphNode
    """
    The node asked about.
    """

    edge: GraphEdge
    """
    The edge asked.
    """

    def error_message(self) -> str:
        return f"The node '{self.node.name}' is not an end of the edge {self.edge}."

    def suggest_correction(self) -> str:
        return "Ask an edge about one of its two nodes."


# %% the graphs an equivalence class stands for


@dataclass
class InconsistentGraph(ProbabilisticModelException):
    """
    Raised when no way of orienting a graph's undirected edges gives a directed acyclic
    graph with the graph's unshielded colliders.
    """

    undirected_edge_count: int
    """
    How many undirected edges were oriented.
    """

    def error_message(self) -> str:
        return (
            f"None of the orientations of the graph's {self.undirected_edge_count} "
            f"undirected edges is acyclic and keeps its colliders."
        )

    def suggest_correction(self) -> str:
        return "Check the directed edges the background knowledge requires."


@dataclass
class EquivalenceClassTooLarge(ProbabilisticModelException):
    """
    Raised when a graph stands for more directed acyclic graphs than are listed.
    """

    maximum_member_graphs: int
    """
    How many are listed.
    """

    def error_message(self) -> str:
        return (
            f"The graph stands for more than {self.maximum_member_graphs} directed "
            f"acyclic graphs."
        )

    def suggest_correction(self) -> str:
        return (
            "Orient edges with domain causal knowledge, or raise the graph's "
            "maximum_member_graphs."
        )


@dataclass(kw_only=True)
class NeitherDirectedNorBidirectedEdge(ProbabilisticModelException):
    """
    Raised when a graph of directed and bidirected edges is given an edge of another
    kind.
    """

    edge: GraphEdge
    """
    The edge given.
    """

    def error_message(self) -> str:
        return f"The edge {self.edge} is neither directed nor bidirected."

    def suggest_correction(self) -> str:
        return "Give the graph only directed and bidirected edges."


@dataclass(kw_only=True)
class CyclicDirectedEdges(ProbabilisticModelException):
    """
    Raised when a graph whose directed edges form a cycle is asked for the directed
    acyclic graphs it stands for, of which there are none.
    """

    cycle: list[GraphNode]
    """
    The nodes of one cycle, in its order.
    """

    def error_message(self) -> str:
        listed = " → ".join(node.name for node in [*self.cycle, self.cycle[0]])
        return f"The directed edges form the cycle {listed}."

    def suggest_correction(self) -> str:
        return "Remove one of the cycle's edges."


# %% learning a graph


@dataclass
class TooFewVariablesToScore(ProbabilisticModelException):
    """
    Raised when a graph is to be learned by its score over fewer variables than the
    score is defined for.
    """

    variable_count: int
    """
    How many variables the graph is to be learned over.
    """

    minimum_variable_count: int
    """
    How many the score needs.
    """

    def error_message(self) -> str:
        return (
            f"The graph score needs at least {self.minimum_variable_count} variables "
            f"that vary, but the table has {self.variable_count}."
        )

    def suggest_correction(self) -> str:
        return "Learn the graph of this table with the Peter-Clark algorithm instead."


@dataclass(kw_only=True)
class NonNumericColumns(ProbabilisticModelException):
    """
    Raised when a learner whose test or score needs numbers is given columns that hold
    none.
    """

    column_names: list[str]
    """
    The names of the columns that hold no numbers.
    """

    def error_message(self) -> str:
        return (
            "The test or score needs numeric columns, but "
            f"{', '.join(self.column_names)} hold none."
        )

    def suggest_correction(self) -> str:
        return "Encode those columns as numbers, or choose a test or score on levels."


class KnowledgeContradictionKind(StrEnum):
    """
    How domain knowledge can contradict a graph learned without it.
    """

    EDGE_AGAINST_KNOWLEDGE = "directed against the knowledge"
    """
    A directed edge the tiers or the forbidden edges rule out.
    """

    REQUIRED_EDGE_MISSING = "required but not learned"
    """
    A required edge between nodes that are not adjacent, or directed the other way.
    """

    ADJACENCY_FORBIDDEN_BOTH_WAYS = "adjacent though forbidden both ways"
    """
    Two adjacent nodes, neither of which may cause the other.
    """


@dataclass(kw_only=True)
class KnowledgeContradiction:
    """
    One pair of nodes where domain knowledge contradicts a learned graph.
    """

    kind: KnowledgeContradictionKind
    """
    How the knowledge contradicts the graph.
    """

    first: str
    """
    The name of the cause the knowledge or the graph names first.
    """

    second: str
    """
    The name of the other node.
    """

    def __str__(self) -> str:
        """
        :return: The pair as an edge from the first node, and how it contradicts.
        """
        return f"{self.first} → {self.second}: {self.kind}"


@dataclass(kw_only=True)
class KnowledgeContradictsLearnedStructure(ProbabilisticModelException):
    """
    Raised when domain knowledge applied after a search contradicts the graph it found,
    which then stands for no directed graph that obeys the knowledge.
    """

    contradictions: list[KnowledgeContradiction]
    """
    Every pair where the knowledge contradicts the graph.
    """

    def error_message(self) -> str:
        return (
            "The domain knowledge contradicts the learned graph: "
            + "; ".join(str(contradiction) for contradiction in self.contradictions)
            + "."
        )

    def suggest_correction(self) -> str:
        return (
            "Revise the knowledge, or learn with the Peter-Clark algorithm, whose "
            "search obeys it."
        )


@dataclass(kw_only=True)
class UnsupportedKnowledge(ProbabilisticModelException, ABC):
    """
    Raised when a learner is given a kind of knowledge it cannot honour; a subclass says
    why.
    """

    kind: KnowledgeKind
    """
    The kind of knowledge given.
    """


@dataclass(kw_only=True)
class UnsupportedKnowledgeUnderLatentConfounding(UnsupportedKnowledge):
    """
    Raised when knowledge is given to a learner that allows hidden confounders which it
    would turn into causal claims the data does not support.
    """

    def error_message(self) -> str:
        return (
            f"The learner allows hidden confounders and cannot use {self.kind}: it "
            f"would orient edges as if no hidden variable caused both their ends."
        )

    def suggest_correction(self) -> str:
        return self.kind.correction_under_latent_confounding


@dataclass(kw_only=True)
class UnsupportedKnowledgeOfAnyKind(UnsupportedKnowledge):
    """
    Raised when knowledge is given to a learner that takes none.
    """

    def error_message(self) -> str:
        return f"The learner takes no knowledge, so it cannot use {self.kind}."

    def suggest_correction(self) -> str:
        return (
            "Learn without the knowledge, or with the Peter-Clark algorithm, whose "
            "search obeys it."
        )


@dataclass(kw_only=True)
class TooManyVariablesToSearchExactly(ProbabilisticModelException):
    """
    Raised when an exact search is asked for over more variables than it is allowed,
    since its time and memory grow exponentially with them.
    """

    variable_count: int
    """
    How many variables were given.
    """

    maximum_variable_count: int
    """
    The most variables the search is allowed.
    """

    def error_message(self) -> str:
        return (
            f"An exact search over {self.variable_count} variables is not attempted; "
            f"at most {self.maximum_variable_count} are allowed."
        )

    def suggest_correction(self) -> str:
        return (
            "Learn from fewer variables, raise the learner's maximum variable count, or "
            "use a greedy search."
        )


@dataclass(kw_only=True)
class RequiredEdgesFormACycle(ProbabilisticModelException):
    """
    Raised when the required edges of the domain causal knowledge form a directed cycle,
    which no acyclic graph contains.
    """

    edges: list[tuple[str, str]]
    """
    The required edges, each as its parent's and child's names.
    """

    def error_message(self) -> str:
        listed = ", ".join(f"{parent} → {child}" for parent, child in self.edges)
        return f"The required edges {listed} form a directed cycle."

    def suggest_correction(self) -> str:
        return "Remove the required edge that closes the cycle."


@dataclass(kw_only=True)
class UnsupportedKnowledgeAboutDirectEdges(UnsupportedKnowledge):
    """
    Raised when knowledge about direct edges is given to a learner that takes knowledge
    only as which variables a directed path may lead from.
    """

    def error_message(self) -> str:
        return (
            f"The learner takes knowledge only about directed paths and cannot use "
            f"{self.kind}, which name direct edges."
        )

    def suggest_correction(self) -> str:
        return "Give tiers instead, or learn with the Peter-Clark algorithm."


@dataclass(kw_only=True)
class FewValuedColumns(ProbabilisticModelException):
    """
    Raised when a learner of continuous columns is given columns of a few values, which
    its model of the columns does not describe.
    """

    column_names: list[str]
    """
    The names of the columns of few values.
    """

    maximum_value_count: int
    """
    The most distinct values a column may hold and still be refused.
    """

    def error_message(self) -> str:
        return (
            f"{', '.join(self.column_names)} hold at most {self.maximum_value_count} "
            "distinct values, too few for a continuous column."
        )

    def suggest_correction(self) -> str:
        return "Learn from these columns with a learner of discrete columns."


# %% adjustment sets


@dataclass
class InvalidAdjustmentSet(ProbabilisticModelException):
    """
    Raised when a declared adjustment set does not identify the effect of the cause on
    the effect in a graph the causal graph stands for.
    """

    cause: GraphNode
    """
    The cause.
    """

    effect: GraphNode
    """
    The effect.
    """

    declared: AdjustmentSet
    """
    The declared adjustment set.
    """

    reason: InvalidAdjustmentReason
    """
    Why the set fails the adjustment criterion there.
    """

    member_index: int | None
    """
    The position of a member graph the set fails in; ``None`` for a graph that stands
    for no list of member graphs.
    """

    def error_message(self) -> str:
        where = (
            "the graph"
            if self.member_index is None
            else f"member graph {self.member_index}"
        )
        return (
            f"Adjusting for {self.declared.names} does not "
            f"identify the effect of '{self.cause.name}' on '{self.effect.name}': "
            f"{self.reason} in {where}."
        )

    def suggest_correction(self) -> str:
        return "Leave the adjustment set to be chosen from the learned graph."


@dataclass(kw_only=True)
class NoAdjustmentCriterionForGraph(ProbabilisticModelException):
    """
    Raised when an adjustment set is to be chosen from a kind of graph no adjustment
    criterion checks.
    """

    graph_kind: str
    """
    The name of the graph's class.
    """

    def error_message(self) -> str:
        return f"No adjustment criterion checks a {self.graph_kind}."

    def suggest_correction(self) -> str:
        return (
            "Bind a subclass of AdjustmentCriterion to the graph's class, or choose "
            "the set from a CausalGraph or an AncestralGraph."
        )


@dataclass(kw_only=True)
class QuerySpansSeveralParts(ProbabilisticModelException):
    """
    Raised when a causal query over a structure learned one table per collection names
    attributes of two collections, or of two parts of one collection.
    """

    variable_names: list[str]
    """
    The names of the query's cause, effect and declared confounders.
    """

    parts: list[str]
    """
    The parts they reach, each as its collection and position.
    """

    def error_message(self) -> str:
        return (
            f"The variables {self.variable_names} are attributes of the parts "
            f"{self.parts}, but each learned graph holds one part of one collection."
        )

    def suggest_correction(self) -> str:
        return (
            "Ask about the attributes of one part at a time, or learn the structure "
            "with a learner that assumes no hidden confounders."
        )
