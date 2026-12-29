"""Registers the relevance reward with ms-swift. Loaded through ``external_plugins``."""
from swift.rewards import ORM, orms

from ecom_posttrain.relevance.task import parse_label


class Relevance(ORM):
    """1 when the answer starts with the human label, otherwise 0."""

    def __call__(self, completions, relevance, **kwargs):
        return [float(parse_label(text) == int(label)) for text, label in zip(completions, relevance)]


orms["relevance"] = Relevance
