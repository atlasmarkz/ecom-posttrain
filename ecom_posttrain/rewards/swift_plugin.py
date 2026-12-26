"""Registers the reward rules with ms-swift. Loaded through ``external_plugins``."""
from swift.rewards import ORM, orms

from ecom_posttrain.rewards.rules import RULES


def _reward(rule):
    class RuleReward(ORM):
        def __call__(self, completions, meta, **kwargs):
            return [rule(text, m) for text, m in zip(completions, meta)]

    RuleReward.__name__ = f"Ecom{rule.__name__.title()}"
    return RuleReward


for _name, _rule in RULES.items():
    orms[f"ecom_{_name}"] = _reward(_rule)
