"""Nightshift — overnight unittest->pytest migration harness on Sail.

A long-running background agent that migrates a codebase's tests file by file,
grinding the hard tail overnight with cheap open-model tokens and a durable
sandbox. See the design spec for the full thesis.
"""

__version__ = "0.1.0"  # v1: synchronous loop, end-to-end on the seed repo
