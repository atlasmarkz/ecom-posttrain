"""Registers the ``label_first`` loss scale with ms-swift. ``configs/training/sft.yaml`` uses it.

An SFT answer is one label token followed by about 67 reasoning tokens, so with
equal weights the label is about 1/70 of the loss. In the label-only baseline it
is one of three trained tokens. A weight of 33 gives it the same 1/3 here.
"""
import re

from swift.loss_scale import LossScale, loss_scale_map

LABEL_WEIGHT = 33.0
_LABEL = re.compile(r"((?:<think>\s*</think>\s*)?)([0-3])(?=\n|$)")


class LabelFirst(LossScale):
    is_binary = False

    def get_loss_scale(self, context, **kwargs):
        match = _LABEL.match(context) if isinstance(context, str) else None
        if match is None:
            return super().get_loss_scale(context, **kwargs)
        parts = [(match[1], 1.0), (match[2], LABEL_WEIGHT), (context[match.end():], 1.0)]
        return [text for text, _ in parts if text], [weight for text, weight in parts if text]


loss_scale_map["label_first"] = LabelFirst
