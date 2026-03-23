"""agent-xp: Retrieval-augmented experience learning framework for LLM agents.

Stores, retrieves, and selects past task execution trajectories so agents
can learn from prior runs. Supports similarity-based querying, optimal
trajectory selection, and export for LoRA fine-tuning.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Step:
    """A single action within a trajectory."""
    action: str
    observation: str
    reasoning: str = ""
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class Trajectory:
    """A complete task execution trajectory."""
    task: str
    steps: list[Step]
    outcome: str  # "success" | "failure" | "partial"
    reward: float = 0.0  # scalar reward signal, higher is better
    metadata: dict[str, Any] = field(default_factory=dict)
    trajectory_id: str = ""
    created_at: float = 0.0

    def __post_init__(self) -> None:
        if self.created_at == 0.0:
            self.created_at = time.time()
        if not self.trajectory_id:
            content = f"{self.task}:{self.created_at}:{len(self.steps)}"
            self.trajectory_id = hashlib.sha256(content.encode()).hexdigest()[:16]

    @property
    def is_successful(self) -> bool:
        return self.outcome == "success"

    @property
    def length(self) -> int:
        return len(self.steps)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    tokens: list[str] = []
    current = []
    for ch in text:
        if ch.isalnum():
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return tokens


def _term_frequencies(tokens: list[str]) -> dict[str, float]:
    """Compute normalized term frequencies."""
    if not tokens:
        return {}
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    total = len(tokens)
    return {t: c / total for t, c in counts.items()}


def compute_embedding(text: str, vocab: list[str]) -> list[float]:
    """Compute a TF-based embedding vector over the given vocabulary.

    Uses term-frequency representation projected onto a fixed vocabulary.
    This gives a deterministic, dependency-free embedding suitable for
    similarity search without requiring an external model.
    """
    tf = _term_frequencies(_tokenize(text))
    return [tf.get(word, 0.0) for word in vocab]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Experience Store
# ---------------------------------------------------------------------------

class ExperienceStore:
    """Persistent store for task execution trajectories.

    Maintains an in-memory index with optional JSON persistence.
    Supports similarity-based retrieval using TF-based embeddings built
    from trajectory text (task description + action sequence).
    """

    def __init__(self, storage_path: str | Path | None = None) -> None:
        self._trajectories: dict[str, Trajectory] = {}
        self._vocab: list[str] = []
        self._embeddings: dict[str, list[float]] = {}
        self._vocab_dirty = True
        self.storage_path = Path(storage_path) if storage_path else None
        if self.storage_path and self.storage_path.exists():
            self._load()

    # -- Storage operations --------------------------------------------------

    def add(self, trajectory: Trajectory) -> str:
        """Store a trajectory and return its ID."""
        self._trajectories[trajectory.trajectory_id] = trajectory
        self._vocab_dirty = True
        self._save()
        return trajectory.trajectory_id

    def get(self, trajectory_id: str) -> Trajectory | None:
        """Retrieve a trajectory by ID."""
        return self._trajectories.get(trajectory_id)

    def remove(self, trajectory_id: str) -> bool:
        """Remove a trajectory. Returns True if it existed."""
        if trajectory_id in self._trajectories:
            del self._trajectories[trajectory_id]
            self._embeddings.pop(trajectory_id, None)
            self._vocab_dirty = True
            self._save()
            return True
        return False

    def list_all(self) -> list[Trajectory]:
        """Return all stored trajectories."""
        return list(self._trajectories.values())

    @property
    def size(self) -> int:
        return len(self._trajectories)

    # -- Text representation -------------------------------------------------

    @staticmethod
    def _trajectory_text(t: Trajectory) -> str:
        """Flatten trajectory into searchable text."""
        parts = [t.task]
        for step in t.steps:
            parts.append(step.action)
            parts.append(step.observation)
            if step.reasoning:
                parts.append(step.reasoning)
        return " ".join(parts)

    # -- Vocabulary and embedding management ---------------------------------

    def _rebuild_vocab(self) -> None:
        """Rebuild shared vocabulary from all stored trajectories."""
        word_set: set[str] = set()
        for t in self._trajectories.values():
            word_set.update(_tokenize(self._trajectory_text(t)))
        self._vocab = sorted(word_set)
        # Recompute all embeddings against new vocab
        self._embeddings = {}
        for tid, t in self._trajectories.items():
            text = self._trajectory_text(t)
            self._embeddings[tid] = compute_embedding(text, self._vocab)
        self._vocab_dirty = False

    def _ensure_embeddings(self) -> None:
        if self._vocab_dirty:
            self._rebuild_vocab()

    # -- Similarity-based retrieval ------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
        outcome_filter: str | None = None,
    ) -> list[tuple[Trajectory, float]]:
        """Find the most similar trajectories to a query string.

        Args:
            query: Natural-language task description or search text.
            top_k: Maximum number of results to return.
            min_similarity: Minimum cosine similarity threshold.
            outcome_filter: If set, only return trajectories with this outcome
                            ("success", "failure", "partial").

        Returns:
            List of (trajectory, similarity_score) tuples, sorted by
            descending similarity.
        """
        if not self._trajectories:
            return []

        self._ensure_embeddings()
        query_emb = compute_embedding(query, self._vocab)

        scored: list[tuple[str, float]] = []
        for tid, emb in self._embeddings.items():
            sim = cosine_similarity(query_emb, emb)
            if sim >= min_similarity:
                if outcome_filter is None or self._trajectories[tid].outcome == outcome_filter:
                    scored.append((tid, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for tid, sim in scored[:top_k]:
            results.append((self._trajectories[tid], sim))
        return results

    # -- Persistence ---------------------------------------------------------

    def _save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        data = []
        for t in self._trajectories.values():
            entry = {
                "trajectory_id": t.trajectory_id,
                "task": t.task,
                "outcome": t.outcome,
                "reward": t.reward,
                "metadata": t.metadata,
                "created_at": t.created_at,
                "steps": [
                    {
                        "action": s.action,
                        "observation": s.observation,
                        "reasoning": s.reasoning,
                        "timestamp": s.timestamp,
                    }
                    for s in t.steps
                ],
            }
            data.append(entry)
        self.storage_path.write_text(json.dumps(data, indent=2))

    def _load(self) -> None:
        if self.storage_path is None or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text())
        for entry in raw:
            steps = [
                Step(
                    action=s["action"],
                    observation=s["observation"],
                    reasoning=s.get("reasoning", ""),
                    timestamp=s.get("timestamp", 0.0),
                )
                for s in entry["steps"]
            ]
            t = Trajectory(
                task=entry["task"],
                steps=steps,
                outcome=entry["outcome"],
                reward=entry.get("reward", 0.0),
                metadata=entry.get("metadata", {}),
                trajectory_id=entry["trajectory_id"],
                created_at=entry.get("created_at", 0.0),
            )
            self._trajectories[t.trajectory_id] = t
        self._vocab_dirty = True


# ---------------------------------------------------------------------------
# Trajectory Selector
# ---------------------------------------------------------------------------

class TrajectorySelector:
    """Selects optimal trajectories from retrieved candidates.

    Implements multiple selection strategies:
    - reward-based: prefer highest reward
    - success-first: prefer successful outcomes, then by reward
    - diversity: maximize coverage of different action patterns
    - shortest-path: prefer trajectories that achieve goals in fewer steps
    """

    @staticmethod
    def by_reward(
        candidates: list[tuple[Trajectory, float]],
        top_k: int = 3,
        similarity_weight: float = 0.3,
        reward_weight: float = 0.7,
    ) -> list[Trajectory]:
        """Select trajectories by weighted combination of similarity and reward."""
        if not candidates:
            return []

        # Normalize rewards to [0, 1]
        rewards = [t.reward for t, _ in candidates]
        min_r, max_r = min(rewards), max(rewards)
        reward_range = max_r - min_r if max_r != min_r else 1.0

        scored = []
        for traj, sim in candidates:
            norm_reward = (traj.reward - min_r) / reward_range
            score = similarity_weight * sim + reward_weight * norm_reward
            scored.append((traj, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:top_k]]

    @staticmethod
    def success_first(
        candidates: list[tuple[Trajectory, float]],
        top_k: int = 3,
    ) -> list[Trajectory]:
        """Prefer successful trajectories, break ties by reward then similarity."""
        if not candidates:
            return []

        def sort_key(item: tuple[Trajectory, float]) -> tuple[int, float, float]:
            traj, sim = item
            success_rank = 0 if traj.is_successful else 1
            return (success_rank, -traj.reward, -sim)

        ordered = sorted(candidates, key=sort_key)
        return [t for t, _ in ordered[:top_k]]

    @staticmethod
    def shortest_path(
        candidates: list[tuple[Trajectory, float]],
        top_k: int = 3,
        min_similarity: float = 0.0,
    ) -> list[Trajectory]:
        """Prefer shorter successful trajectories (fewer steps)."""
        if not candidates:
            return []

        # Filter to successful or keep all if none successful
        successful = [(t, s) for t, s in candidates if t.is_successful and s >= min_similarity]
        pool = successful if successful else [(t, s) for t, s in candidates if s >= min_similarity]
        if not pool:
            pool = candidates

        pool.sort(key=lambda x: (x[0].length, -x[1]))
        return [t for t, _ in pool[:top_k]]

    @staticmethod
    def diverse(
        candidates: list[tuple[Trajectory, float]],
        top_k: int = 3,
    ) -> list[Trajectory]:
        """Select diverse trajectories using greedy maximal marginal relevance.

        Balances relevance (similarity to query) with diversity (dissimilarity
        to already-selected trajectories).
        """
        if not candidates:
            return []
        if len(candidates) <= top_k:
            return [t for t, _ in candidates]

        # Extract action sequences as sets for diversity comparison
        def action_set(t: Trajectory) -> set[str]:
            return {step.action for step in t.steps}

        def jaccard(a: set[str], b: set[str]) -> float:
            if not a and not b:
                return 1.0
            union = a | b
            if not union:
                return 1.0
            return len(a & b) / len(union)

        selected: list[tuple[Trajectory, float]] = []
        remaining = list(candidates)

        # Pick highest-similarity first
        remaining.sort(key=lambda x: x[1], reverse=True)
        selected.append(remaining.pop(0))

        lambda_param = 0.5  # balance relevance vs diversity

        while len(selected) < top_k and remaining:
            best_idx = 0
            best_mmr = -float("inf")
            for i, (traj, sim) in enumerate(remaining):
                # Max similarity to any already-selected trajectory
                max_overlap = max(
                    jaccard(action_set(traj), action_set(sel))
                    for sel, _ in selected
                )
                mmr = lambda_param * sim - (1 - lambda_param) * max_overlap
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = i
            selected.append(remaining.pop(best_idx))

        return [t for t, _ in selected]


# ---------------------------------------------------------------------------
# LoRA Fine-tuning Data Exporter
# ---------------------------------------------------------------------------

@dataclass
class FineTuneExample:
    """A single training example for LoRA fine-tuning."""
    system_prompt: str
    user_input: str
    assistant_output: str

    def to_chat_format(self) -> list[dict[str, str]]:
        """Convert to chat-style message list."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self.user_input})
        messages.append({"role": "assistant", "content": self.assistant_output})
        return messages

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LoRAExporter:
    """Converts selected trajectories into fine-tuning datasets for LoRA.

    Supports multiple export formats and trajectory-to-prompt conversion
    strategies.
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are a capable agent that learns from past experience. "
        "Given a task, plan and execute a sequence of actions to accomplish it."
    )

    def __init__(self, system_prompt: str | None = None) -> None:
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT

    def trajectory_to_examples(
        self,
        trajectory: Trajectory,
        strategy: str = "full",
    ) -> list[FineTuneExample]:
        """Convert a trajectory into fine-tuning examples.

        Strategies:
        - "full": one example with the entire trajectory as assistant output
        - "stepwise": one example per step, with context from prior steps
        - "outcome": task + outcome summary only
        """
        if strategy == "full":
            return self._full_strategy(trajectory)
        elif strategy == "stepwise":
            return self._stepwise_strategy(trajectory)
        elif strategy == "outcome":
            return self._outcome_strategy(trajectory)
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

    def _full_strategy(self, t: Trajectory) -> list[FineTuneExample]:
        """Single example with the complete action sequence."""
        steps_text = []
        for i, step in enumerate(t.steps, 1):
            parts = [f"Step {i}:"]
            if step.reasoning:
                parts.append(f"  Reasoning: {step.reasoning}")
            parts.append(f"  Action: {step.action}")
            parts.append(f"  Observation: {step.observation}")
            steps_text.append("\n".join(parts))

        assistant_output = "\n\n".join(steps_text)
        if t.outcome:
            assistant_output += f"\n\nOutcome: {t.outcome}"

        return [
            FineTuneExample(
                system_prompt=self.system_prompt,
                user_input=f"Task: {t.task}",
                assistant_output=assistant_output,
            )
        ]

    def _stepwise_strategy(self, t: Trajectory) -> list[FineTuneExample]:
        """One example per step, accumulating context."""
        examples = []
        context_parts = [f"Task: {t.task}"]

        for i, step in enumerate(t.steps):
            user_input = "\n".join(context_parts)
            if i > 0:
                user_input += "\n\nWhat should I do next?"

            response_parts = []
            if step.reasoning:
                response_parts.append(f"Reasoning: {step.reasoning}")
            response_parts.append(f"Action: {step.action}")

            examples.append(
                FineTuneExample(
                    system_prompt=self.system_prompt,
                    user_input=user_input,
                    assistant_output="\n".join(response_parts),
                )
            )

            context_parts.append(f"Action: {step.action}")
            context_parts.append(f"Observation: {step.observation}")

        return examples

    def _outcome_strategy(self, t: Trajectory) -> list[FineTuneExample]:
        """Single example focusing on task and final outcome."""
        actions = [step.action for step in t.steps]
        assistant_output = (
            f"Plan:\n" +
            "\n".join(f"  {i}. {a}" for i, a in enumerate(actions, 1)) +
            f"\n\nOutcome: {t.outcome}"
        )
        return [
            FineTuneExample(
                system_prompt=self.system_prompt,
                user_input=f"Task: {t.task}",
                assistant_output=assistant_output,
            )
        ]

    def export_dataset(
        self,
        trajectories: list[Trajectory],
        output_path: str | Path,
        strategy: str = "full",
        format: str = "jsonl",
    ) -> int:
        """Export trajectories as a fine-tuning dataset.

        Args:
            trajectories: Trajectories to convert.
            output_path: Path to write the dataset file.
            strategy: Conversion strategy ("full", "stepwise", "outcome").
            format: Output format ("jsonl" or "json").

        Returns:
            Number of examples written.
        """
        examples: list[FineTuneExample] = []
        for t in trajectories:
            examples.extend(self.trajectory_to_examples(t, strategy=strategy))

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "jsonl":
            lines = []
            for ex in examples:
                record = {"messages": ex.to_chat_format()}
                lines.append(json.dumps(record))
            output_path.write_text("\n".join(lines) + "\n" if lines else "")
        elif format == "json":
            records = [{"messages": ex.to_chat_format()} for ex in examples]
            output_path.write_text(json.dumps(records, indent=2))
        else:
            raise ValueError(f"Unknown format: {format!r}")

        return len(examples)


# ---------------------------------------------------------------------------
# AgentXP — top-level facade
# ---------------------------------------------------------------------------

class AgentXP:
    """Main entry point for the experience learning framework.

    Combines the experience store, trajectory selector, and LoRA exporter
    into a single, easy-to-use interface.
    """

    def __init__(
        self,
        storage_path: str | Path | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.store = ExperienceStore(storage_path=storage_path)
        self.selector = TrajectorySelector()
        self.exporter = LoRAExporter(system_prompt=system_prompt)

    def record(
        self,
        task: str,
        steps: list[dict[str, str]],
        outcome: str,
        reward: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Record a task execution trajectory.

        Args:
            task: Natural-language task description.
            steps: List of dicts with keys "action", "observation",
                   and optionally "reasoning".
            outcome: "success", "failure", or "partial".
            reward: Scalar reward signal.
            metadata: Optional extra metadata.

        Returns:
            The trajectory ID.
        """
        step_objs = [
            Step(
                action=s["action"],
                observation=s["observation"],
                reasoning=s.get("reasoning", ""),
            )
            for s in steps
        ]
        trajectory = Trajectory(
            task=task,
            steps=step_objs,
            outcome=outcome,
            reward=reward,
            metadata=metadata or {},
        )
        return self.store.add(trajectory)

    def query(
        self,
        task: str,
        top_k: int = 5,
        strategy: str = "reward",
        outcome_filter: str | None = None,
        min_similarity: float = 0.0,
    ) -> list[Trajectory]:
        """Find and select the best past trajectories for a given task.

        Args:
            task: Natural-language description of the current task.
            top_k: Number of trajectories to return.
            strategy: Selection strategy — "reward", "success_first",
                      "shortest", or "diverse".
            outcome_filter: Only consider trajectories with this outcome.
            min_similarity: Minimum similarity threshold for retrieval.

        Returns:
            Selected trajectories, ordered by the chosen strategy.
        """
        # Retrieve a broad set of candidates
        candidates = self.store.retrieve(
            query=task,
            top_k=top_k * 3,  # over-retrieve for selection
            min_similarity=min_similarity,
            outcome_filter=outcome_filter,
        )

        if not candidates:
            return []

        if strategy == "reward":
            return self.selector.by_reward(candidates, top_k=top_k)
        elif strategy == "success_first":
            return self.selector.success_first(candidates, top_k=top_k)
        elif strategy == "shortest":
            return self.selector.shortest_path(candidates, top_k=top_k)
        elif strategy == "diverse":
            return self.selector.diverse(candidates, top_k=top_k)
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

    def export_for_finetuning(
        self,
        task: str | None = None,
        trajectories: list[Trajectory] | None = None,
        output_path: str | Path = "finetune_data.jsonl",
        strategy: str = "full",
        format: str = "jsonl",
        top_k: int = 10,
        selection_strategy: str = "reward",
    ) -> int:
        """Export experience data for LoRA fine-tuning.

        Either provide trajectories directly or specify a task to query for
        relevant ones.

        Returns:
            Number of training examples written.
        """
        if trajectories is None:
            if task is None:
                # Export all successful trajectories
                trajectories = [
                    t for t in self.store.list_all() if t.is_successful
                ]
            else:
                trajectories = self.query(
                    task, top_k=top_k, strategy=selection_strategy
                )

        return self.exporter.export_dataset(
            trajectories,
            output_path=output_path,
            strategy=strategy,
            format=format,
        )

    def augment_prompt(
        self,
        task: str,
        top_k: int = 3,
        strategy: str = "success_first",
    ) -> str:
        """Generate an augmented prompt that includes relevant past experience.

        Useful for retrieval-augmented generation where past trajectories
        are injected into the agent's context.

        Returns:
            A prompt string with the task and relevant experience.
        """
        relevant = self.query(task, top_k=top_k, strategy=strategy)

        parts = [f"Current task: {task}\n"]

        if relevant:
            parts.append("Relevant past experience:\n")
            for i, traj in enumerate(relevant, 1):
                parts.append(f"--- Experience {i} (outcome: {traj.outcome}, reward: {traj.reward}) ---")
                parts.append(f"Task: {traj.task}")
                for j, step in enumerate(traj.steps, 1):
                    parts.append(f"  Step {j}: {step.action} -> {step.observation}")
                parts.append("")
        else:
            parts.append("No relevant past experience found.\n")

        parts.append("Based on the above, plan and execute the current task.")
        return "\n".join(parts)
