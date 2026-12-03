"""
Tests for the truth a learned graph is compared with: the maximally oriented graph, the
graph of a learner's class, valid adjustment sets and exact interventional
distributions.
"""

from __future__ import annotations

import numpy as np

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.identification import AdjustmentSet

from experiments.causal_structure_learning.datasets import DatasetSpecification
from experiments.causal_structure_learning.truth import GraphTruth, IdentifiedClass

from .models import noisy_or_fork

# %% the true graph in a learner's class


def chain_truth() -> GraphTruth:
    """
    :return: The truth A → B → C.
    """
    return GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("A", "B"), ("B", "C")])
    )


def test_the_equivalence_class_of_a_chain_is_undirected():
    truth = chain_truth()
    a, b, c = truth.observed_nodes

    graph = truth.equivalence_class(knowledge=DomainCausalKnowledge())

    assert set(graph.edges()) == {
        GraphEdge.undirected_edge(a, b),
        GraphEdge.undirected_edge(b, c),
    }


def test_tiers_orient_the_chain_and_what_they_imply():
    truth = chain_truth()
    a, b, c = truth.observed_nodes

    graph = truth.equivalence_class(
        knowledge=DomainCausalKnowledge(tiers=[["A"], ["B", "C"]])
    )

    assert set(graph.edges()) == {
        GraphEdge.directed_edge(a, b),
        GraphEdge.directed_edge(b, c),
    }


def test_the_context_orients_its_edges_in_the_true_class():
    truth = GraphTruth(
        graph=DirectedGraphWithHiddenNodes(
            directed=[(DatasetSpecification.context_name, "A"), ("A", "B")]
        )
    )

    graph = truth.graph_in_class(
        identified=IdentifiedClass.EQUIVALENCE_CLASS_WITH_CONTEXT,
        knowledge=DomainCausalKnowledge(),
    )

    assert [
        (edge.is_directed, edge.parent.name, edge.child.name)
        for edge in sorted(graph.edges(), key=lambda edge: edge.child.name)
    ] == [(True, DatasetSpecification.context_name, "A"), (True, "A", "B")]


def test_the_directed_acyclic_graph_keeps_every_direction_of_the_chain():
    truth = chain_truth()

    graph = truth.graph_in_class(
        identified=IdentifiedClass.DIRECTED_ACYCLIC_GRAPH,
        knowledge=DomainCausalKnowledge(),
    )

    assert {(edge.parent.name, edge.child.name) for edge in graph.edges()} == {
        ("A", "B"),
        ("B", "C"),
    }


def test_an_equivalence_class_has_no_true_graph_with_hidden_nodes():
    truth = GraphTruth(graph=noisy_or_fork(hidden=["Z"]).graph)

    assert (
        truth.graph_in_class(
            identified=IdentifiedClass.EQUIVALENCE_CLASS,
            knowledge=DomainCausalKnowledge(),
        )
        is None
    )


def test_the_partial_ancestral_graph_is_the_true_graph_of_its_class():
    graph = noisy_or_fork(hidden=["Z"]).graph
    truth = GraphTruth(graph=graph)

    target = truth.graph_in_class(
        identified=IdentifiedClass.PARTIAL_ANCESTRAL_GRAPH,
        knowledge=DomainCausalKnowledge(),
    )

    assert set(target.edges()) == set(graph.partial_ancestral_graph().edges())


def test_the_latent_projection_is_the_true_graph_of_its_class():
    graph = noisy_or_fork(hidden=["Z"]).graph
    truth = GraphTruth(graph=graph)

    target = truth.graph_in_class(
        identified=IdentifiedClass.LATENT_PROJECTION,
        knowledge=DomainCausalKnowledge(),
    )

    assert set(target.edges()) == set(graph.latent_projection().edges())


# %% adjustment in the truth


def test_the_confounder_is_the_smallest_valid_set_of_the_fork():
    truth = GraphTruth(graph=noisy_or_fork().graph)
    x, y, z = (truth.graph.node_named(name=name) for name in "XYZ")

    assert truth.smallest_valid_adjustment(
        cause=x, effect=y, maximum_adjustment_size=3
    ) == AdjustmentSet(frozenset({z}))


def test_a_hidden_confounder_leaves_no_valid_set():
    truth = GraphTruth(graph=noisy_or_fork(hidden=["Z"]).graph)
    x, y = (truth.graph.node_named(name=name) for name in "XY")

    assert (
        truth.smallest_valid_adjustment(cause=x, effect=y, maximum_adjustment_size=3)
        is None
    )


# %% exact interventional distributions


def test_the_interventional_distribution_of_the_fork_is_its_truncated_factorization():
    model = noisy_or_fork()
    confounder, effect = model.mechanisms["Z"], model.mechanisms["Y"]
    expected = sum(
        confounder.probabilities(parent_values=[])[0, level]
        * effect.probabilities(parent_values=[np.array([1]), np.array([level])])[0]
        for level in (0, 1)
    )

    np.testing.assert_allclose(
        model.interventional_distribution(cause="X", level=1, effect="Y"), expected
    )
