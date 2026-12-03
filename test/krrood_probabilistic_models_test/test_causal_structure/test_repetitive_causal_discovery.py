"""
Tests for learning a mixed graph with repetitive causal discovery.
"""

from __future__ import annotations

import pytest
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    FewValuedColumns,
    UnsupportedKnowledgeOfAnyKind,
)
from krrood.probabilistic_models.causal_structure.learning import (
    KnowledgeKind,
    RepetitiveCausalDiscoveryStructureLearner,
)

from . import ancestral_graphs, structural_causal_models
from .structural_causal_models import regime_chain
from .test_learning import graph_of
from .test_mixed_graph import named_edges

# %% what it learns


def test_a_hidden_common_cause_is_learned_as_its_latent_projection():
    learned = graph_of(
        structural_causal_models.hidden_confounder_of_a_child(),
        RepetitiveCausalDiscoveryStructureLearner(),
        variable_type=Continuous,
    )

    assert named_edges(learned) == named_edges(
        ancestral_graphs.hidden_confounder_of_a_child().latent_projection()
    )


# %% refusals


def test_columns_of_few_values_raise():
    with pytest.raises(FewValuedColumns):
        graph_of(regime_chain(), RepetitiveCausalDiscoveryStructureLearner())


@pytest.mark.parametrize(
    "domain_knowledge, kind",
    [
        (DomainCausalKnowledge(tiers=[["A"], ["B", "C"]]), KnowledgeKind.TIERS),
        (
            DomainCausalKnowledge(required_edges=[KnownEdge(parent="A", child="B")]),
            KnowledgeKind.REQUIRED_EDGES,
        ),
        (
            DomainCausalKnowledge(forbidden_edges=[KnownEdge(parent="B", child="A")]),
            KnowledgeKind.FORBIDDEN_EDGES,
        ),
    ],
)
def test_knowledge_is_refused(
    domain_knowledge: DomainCausalKnowledge, kind: KnowledgeKind
):
    with pytest.raises(UnsupportedKnowledgeOfAnyKind) as refusal:
        graph_of(
            structural_causal_models.hidden_confounder_of_a_child(),
            RepetitiveCausalDiscoveryStructureLearner(),
            domain_knowledge,
            variable_type=Continuous,
        )

    assert refusal.value.kind is kind
