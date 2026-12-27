"""Training pipelines and data formatters for Stages 2-4 (DAPT, SFT/DPO, GRPO RLVR).

Heavy GPU libraries (torch, transformers, peft, trl, unsloth) are imported lazily
inside training entrypoints so pure-Python helpers, CLI ``--help``, and ``--dry-run``
work cleanly on CPU-only environments.
"""
