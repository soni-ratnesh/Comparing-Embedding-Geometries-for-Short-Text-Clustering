"""Encoder package: text -> dense vector."""

from .sbert import available_encoders, encode, encoder_dim

__all__ = ["encode", "encoder_dim", "available_encoders"]
