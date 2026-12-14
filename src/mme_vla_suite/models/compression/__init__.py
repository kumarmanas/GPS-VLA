"""Lazy legacy exports keep PyTorch out of the JAX policy-compression runtime."""


def __getattr__(name):
    if name in __all__:
        from mme_vla_suite.models.compression import learned_token_compressor
        return getattr(learned_token_compressor, name)
    raise AttributeError(name)

__all__ = [
    "CompressorConfig",
    "LearnedTokenCompressor",
    "LearnedTokenCompressorRuntime",
    "load_compressor",
    "save_compressor",
]
