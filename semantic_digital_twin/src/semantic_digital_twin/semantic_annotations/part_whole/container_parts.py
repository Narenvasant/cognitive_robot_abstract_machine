"""
Mixins for what containers hold, such as the milk in a carton.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship import (
    HasParts,
)

if TYPE_CHECKING:
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk

# %% Contents of containers


@dataclass(eq=False, kw_only=True)
class HasMilk(HasParts, Mixin):
    """
    A mixin class for semantic annotations that hold milk.
    """

    milk: Milk | None = field(
        default=None,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The milk the semantic annotation holds.
    """
