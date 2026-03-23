# agent-xp

**Language:** python
**Source:** https://arxiv.org/abs/2603.18272
**Estimated lines:** 280

## Problem

LLM agents repeat the same mistakes because they can't learn from past task execution trajectories.

## Solution

A retrieval-augmented experience learning framework for LLM agents that stores, retrieves, and fine-tunes on past task trajectories. Implements optimal strategies for experience storage, similarity-based querying, and trajectory selection, then integrates retrieval into LoRA fine-tuning for unseen task generalization. Agent framework developers and automation teams buy this.

## Expected Files

["agent_xp.py","test_agent_xp.py","README.md"]
