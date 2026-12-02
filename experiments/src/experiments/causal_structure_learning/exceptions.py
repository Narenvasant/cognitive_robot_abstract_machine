"""
Exceptions of the causal structure learning benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.causal_structure_learning.external_learners import (
        ExternalProgram,
    )

# %% drawing a dataset


@dataclass(kw_only=True)
class NoGraphWithEnoughHiddenCauses(DataclassException, ValueError):
    """
    Raised when no random graph drawn has enough nodes with two or more children to
    hide.
    """

    hidden_count: int
    """
    How many nodes were to be hidden.
    """

    node_count: int
    """
    How many nodes the graphs had.
    """

    attempts: int
    """
    How many graphs were drawn.
    """

    def error_message(self) -> str:
        return (
            f"None of {self.attempts} random graphs over {self.node_count} nodes had "
            f"{self.hidden_count} nodes that each keep two children when hidden."
        )

    def suggest_correction(self) -> str:
        return "Hide fewer nodes, or draw denser or larger graphs."


@dataclass(kw_only=True)
class RegimesNeedDiscreteMechanisms(DataclassException, ValueError):
    """
    Raised when a dataset of several regimes is asked for with a continuous mechanism,
    whose regimes the benchmark does not draw.
    """

    mechanism: str
    """
    The mechanism asked for.
    """

    def error_message(self) -> str:
        return (
            "Datasets of several regimes are drawn for discrete mechanisms, not "
            f"{self.mechanism}."
        )

    def suggest_correction(self) -> str:
        return "Ask for several regimes with the noisy-or or the categorical mechanism."


# %% external learners


@dataclass(kw_only=True)
class ExternalLearnerFailed(DataclassException, RuntimeError):
    """
    Raised when an external program that learns a graph ends with an error.
    """

    program: ExternalProgram
    """
    The program that failed.
    """

    output: str
    """
    The end of the program's error output.
    """

    def error_message(self) -> str:
        return f"The program {self.program} names failed:\n{self.output}"

    def suggest_correction(self) -> str:
        return "Check that the program runs on its own, and read its error output."
