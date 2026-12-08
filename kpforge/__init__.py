"""KPForge — knowledge extraction pipeline skeleton.

Layering (see the design doc for the reasoning):
    parse -> route -> chunk -> extract -> index
with `core` and `harness` providing the治理 substrate around all of them.

Every capability is exposed as a Tool (kpforge.core.tool.Tool) so that the v0
deterministic pipeline and a future agent harness share one implementation.
"""
__version__ = "0.1.0"