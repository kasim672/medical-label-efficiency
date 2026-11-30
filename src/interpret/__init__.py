"""Interpretability tools: Grad-CAM, attention rollout, faithfulness metrics, patch concepts.

All functions take plain ``torch.nn.Module`` objects. A model returned by the
backbone registry in ``src.models`` is accepted if it follows one of two
conventions: it is itself a module returning class logits, or it exposes the
module that returns logits as ``.backbone`` or ``.model`` (see ``unwrap``).
"""
from .common import unwrap
from .faithfulness import deletion_insertion
from .gradcam import GradCAM, find_last_conv
from .rollout import AttentionRollout
from .registry import available_methods, build_explainable, explain, make_gradcam
from .sampling import stratified_sample

__all__ = ["available_methods", "build_explainable", "explain", "make_gradcam", "stratified_sample", "unwrap", "deletion_insertion", "GradCAM", "find_last_conv", "AttentionRollout"]
