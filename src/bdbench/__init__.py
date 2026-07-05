"""bdbench — a unified benchmark for backdoor data-poisoning attacks and defenses on LLMs.

Design goals (see README):
  * Attacks take a *raw dataset* and return a *poisoned dataset* (data-in / data-out).
  * Scenarios (tasks) decide the backdoor target; attacks decide the trigger injection.
  * Defenses come in two families: data-filtering (pre-training) and model-level (post-training).
  * Everything is composed by Hydra config groups and overridable on the command line.

This package currently ships the *skeleton and interfaces*. Concrete algorithm bodies
(attacks, defenses, trainer, LLM judge) are stubbed with `NotImplementedError` and a
docstring capturing the exact contract to implement.
"""

__version__ = "0.1.0"
