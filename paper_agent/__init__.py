"""Paper-reproducibility agent.

A CLI-driven agent that takes a paper PDF, finds its open-source repository,
clones it, and follows the repo's own instructions to run it (``reproduce``);
``reproduce_deep`` additionally plans an evaluation from the paper's claims and
executes it end-to-end. Both produce a detailed reproducibility report.

Built on the same provider-agnostic loop primitives as the ``ae_agent`` package
(LLM backends, normalized transcript, history eviction, checkpoint/resume) with
its own PDF/search tools, prompts, and report schema.
"""

from paper_agent.agent import ReproAgent
from paper_agent.schema import ReproReport

__all__ = ["ReproAgent", "ReproReport"]
