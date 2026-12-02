"""
Tests for learning from continuous columns: Fisher's z, the kernel tests and the
Bayesian information criterion.
"""

from __future__ import annotations

import pytest
from causallearn.search.ScoreBased.GES import ges
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.exceptions import NonNumericColumns
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.learning import (
    ConditionalIndependenceTest,
    GraphScore,
    GreedyEquivalenceSearchStructureLearner,
    PeterClarkStructureLearner,
)

from .structural_causal_models import (
    linear_gaussian_collider,
    linear_gaussian_fork,
    nonlinear_collider,
)
from .test_learning import graph_of

# %% tests of independence on numbers


def directed_pairs(graph) -> set[tuple[str, str]]:
    """
    :return: Each directed edge of the graph as its parent's and child's names.
    """
    return {
        (edge.parent.name, edge.child.name)
        for edge in graph.edges()
        if edge.is_directed
    }


def test_fisher_z_recovers_the_linear_gaussian_collider():
    graph = graph_of(
        linear_gaussian_collider(),
        PeterClarkStructureLearner(
            independence_test=ConditionalIndependenceTest.FISHER_Z
        ),
        variable_type=Continuous,
    )

    assert directed_pairs(graph) == {("A", "C"), ("B", "C")}


def test_fisher_z_with_tiers_recovers_the_linear_gaussian_fork():
    graph = graph_of(
        linear_gaussian_fork(),
        PeterClarkStructureLearner(
            independence_test=ConditionalIndependenceTest.FISHER_Z
        ),
        DomainCausalKnowledge(tiers=[["S"], ["X", "Y"]]),
        variable_type=Continuous,
    )

    source = graph.node("S")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(source, graph.node("X")),
        GraphEdge.directed_edge(source, graph.node("Y")),
    }


@pytest.mark.parametrize(
    "independence_test",
    [ConditionalIndependenceTest.KERNEL, ConditionalIndependenceTest.RANDOMIZED_KERNEL],
)
def test_the_kernel_tests_recover_a_nonlinear_collider(
    independence_test: ConditionalIndependenceTest,
):
    graph = graph_of(
        nonlinear_collider(),
        PeterClarkStructureLearner(independence_test=independence_test),
        variable_type=Continuous,
    )

    assert directed_pairs(graph) == {("A", "C"), ("B", "C")}


def test_a_column_without_numbers_is_refused():
    rows = linear_gaussian_collider().assign(C=lambda rows: rows["C"].astype(str))

    with pytest.raises(NonNumericColumns):
        graph_of(
            rows,
            PeterClarkStructureLearner(
                independence_test=ConditionalIndependenceTest.FISHER_Z
            ),
        )


# %% the Bayesian information criterion


def test_bic_greedy_equivalence_search_matches_causal_learns_with_schwarzs_penalty():
    rows = linear_gaussian_collider()
    learner = GreedyEquivalenceSearchStructureLearner(
        score=GraphScore.BAYESIAN_INFORMATION_CRITERION
    )
    graph = graph_of(rows, learner, variable_type=Continuous)
    expected = ges(
        learner.encode(columns=rows),
        GraphScore.BAYESIAN_INFORMATION_CRITERION,
        node_names=list(rows.columns),
        parameters={"lambda_value": 0.5},
    )["G"]

    assert graph.to_causal_learn_graph().graph.tolist() == expected.graph.tolist()
