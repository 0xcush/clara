"""Two-party additive secret-shared inference over Z_2^64 fixed-point."""

from .fixed import FRAC_BITS, MOD_BITS, SCALE, decode, encode

__all__ = ["FRAC_BITS", "MOD_BITS", "SCALE", "decode", "encode"]
