"""
Dataset generation and loading for patch-level correspondence matching.

This module provides tools for generating training datasets for the
patch correspondence transformer model.
"""

from pnp_transformer.data.template_generator import TemplateGenerator
from pnp_transformer.data.onboarded_model import OnboardedModel
from pnp_transformer.data.camera import CameraIntrinsics