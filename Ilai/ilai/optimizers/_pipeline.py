"""Shared optimizer building blocks (normalize, split). Type-specific rules stay in each module."""

from ilai.core.text_utils import normalize_whitespace, split_instruction_units

__all__ = ["normalize_whitespace", "split_instruction_units"]
