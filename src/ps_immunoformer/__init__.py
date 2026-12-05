"""Pan-sarcoma annotation research preview. Model assets are distributed separately."""
__version__ = "0.1.0a2"


def annotate_h5ad(*args, **kwargs):
    """Annotate a count/log-normalized h5ad; see ps_immunoformer.api."""
    from .api import annotate_h5ad as run
    return run(*args, **kwargs)
