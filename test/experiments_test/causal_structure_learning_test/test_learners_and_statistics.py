"""
Tests for the benchmark's learner configurations and its paired tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.datasets import (
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.truth import IdentifiedClass
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.statistics import PairedTests

# %% where the assumptions hold


@pytest.mark.parametrize(
    "mechanism, hidden_count, holds",
    [
        (Mechanism.NOISY_OR, 0, True),
        (Mechanism.CATEGORICAL, 0, True),
        (Mechanism.NOISY_OR, 1, False),
        (Mechanism.LINEAR_GAUSSIAN, 0, False),
    ],
)
@pytest.mark.parametrize(
    "learner",
    [
        BenchmarkLearner.PETER_CLARK_G_SQUARED,
        BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET,
    ],
)
def test_discrete_learners_assume_discrete_columns_and_no_hidden_cause(
    learner: BenchmarkLearner, mechanism: Mechanism, hidden_count: int, holds: bool
):
    specification = DatasetSpecification(
        mechanism=mechanism,
        node_count=6,
        hidden_count=hidden_count,
        sample_count=250,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
    )

    assert learner.assumptions_hold(specification=specification) is holds


@pytest.mark.parametrize(
    "mechanism, hidden_count, holds",
    [
        (Mechanism.NOISY_OR, 0, True),
        (Mechanism.NOISY_OR, 2, True),
        (Mechanism.LINEAR_GAUSSIAN, 1, False),
    ],
)
def test_fast_causal_inference_allows_hidden_causes(
    mechanism: Mechanism, hidden_count: int, holds: bool
):
    specification = DatasetSpecification(
        mechanism=mechanism,
        node_count=6,
        hidden_count=hidden_count,
        sample_count=250,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
    )

    assert (
        BenchmarkLearner.FAST_CAUSAL_INFERENCE_G_SQUARED.assumptions_hold(
            specification=specification
        )
        is holds
    )


def test_fast_causal_inference_runs_only_without_tiers():
    assert BenchmarkLearner.FAST_CAUSAL_INFERENCE_G_SQUARED.conditions() == [
        KnowledgeCondition.NONE
    ]


def test_exact_searchs_assumptions_hold_only_for_linear_gaussian_columns():
    specifications = [
        DatasetSpecification(
            mechanism=mechanism,
            node_count=6,
            hidden_count=0,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        for mechanism in Mechanism
    ]

    assert {
        specification.mechanism
        for specification in specifications
        if BenchmarkLearner.EXACT_SEARCH_INFORMATION_CRITERION.assumptions_hold(
            specification=specification
        )
    } == {Mechanism.LINEAR_GAUSSIAN}


def test_changing_distribution_runs_and_holds_only_with_regimes():
    pooled, regimes = (
        DatasetSpecification(
            mechanism=Mechanism.NOISY_OR,
            node_count=6,
            hidden_count=0,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
            regime_count=regime_count,
        )
        for regime_count in (1, 3)
    )
    learner = BenchmarkLearner.CHANGING_DISTRIBUTION_G_SQUARED

    assert (
        learner.supports(specification=pooled),
        learner.assumptions_hold(specification=regimes),
        BenchmarkLearner.PETER_CLARK_G_SQUARED.assumptions_hold(specification=regimes),
    ) == (False, True, False)


def test_changing_distribution_is_scored_against_the_class_with_its_context():
    learner = BenchmarkLearner.CHANGING_DISTRIBUTION_G_SQUARED

    assert (learner.identified_class, learner.conditions()) == (
        IdentifiedClass.EQUIVALENCE_CLASS_WITH_CONTEXT,
        list(KnowledgeCondition),
    )


def test_direct_lingams_assumptions_hold_only_for_linear_non_gaussian_columns():
    specifications = [
        DatasetSpecification(
            mechanism=mechanism,
            node_count=6,
            hidden_count=0,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        for mechanism in Mechanism
    ]

    assert {
        specification.mechanism
        for specification in specifications
        if BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN.assumptions_hold(
            specification=specification
        )
    } == {Mechanism.LINEAR_NON_GAUSSIAN}


def test_direct_lingam_is_scored_against_the_true_graph_itself():
    assert (
        BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN.identified_class
        is IdentifiedClass.DIRECTED_ACYCLIC_GRAPH
    )


def test_repetitive_causal_discoverys_assumptions_hold_with_hidden_causes_on_linear_non_gaussian_columns():
    specifications = [
        DatasetSpecification(
            mechanism=mechanism,
            node_count=6,
            hidden_count=hidden_count,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        for mechanism in Mechanism
        for hidden_count in (0, 2)
    ]

    assert {
        (specification.mechanism, specification.hidden_count)
        for specification in specifications
        if BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY.assumptions_hold(
            specification=specification
        )
    } == {(Mechanism.LINEAR_NON_GAUSSIAN, 0), (Mechanism.LINEAR_NON_GAUSSIAN, 2)}


def test_repetitive_causal_discovery_is_scored_against_the_latent_projection():
    assert (
        BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY.identified_class
        is IdentifiedClass.LATENT_PROJECTION
    )


# %% paired tests


def test_wilcoxon_reproduces_scipys_worked_example():
    differences = np.array([6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75])

    result = PairedTests.wilcoxon(first=differences, second=np.zeros(15))

    assert (result.statistic, result.p_value) == pytest.approx((24.0, 0.041259765625))


def test_friedman_reproduces_scipys_worked_example():
    measurements = np.random.default_rng(seed=18).random((6, 10))

    result = PairedTests.friedman(measurements=measurements)

    assert (result.statistic, result.p_value) == pytest.approx(
        (11.428571428571416, 0.043514520866727614)
    )


def test_holm_multiplies_each_p_value_by_its_rank_and_keeps_the_order():
    assert PairedTests.holm_adjusted(p_values=[0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )
