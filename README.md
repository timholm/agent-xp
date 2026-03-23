# agent-xp

Retrieval-augmented experience learning framework for LLM agents.

## What it does

LLM agents repeat the same mistakes because they can't learn from past task execution trajectories. agent-xp solves this by storing, retrieving, and selecting past trajectories so agents improve over time. It uses TF-based embeddings for similarity search, multiple selection strategies (reward, success-first, shortest-path, diversity), and exports selected trajectories as LoRA fine-tuning datasets.

## Install

```bash
pip install agent-xp
```

Requires Python 3.11+.

## Usage

### Record and query past experience

```python
from agent_xp import AgentXP

xp = AgentXP(storage_path="experience.json")

# Record a task execution
xp.record(
    task="login to website",
    steps=[
        {"action": "open browser", "observation": "browser opened"},
        {"action": "navigate to login", "observation": "login page shown"},
        {"action": "enter password", "observation": "logged in"},
    ],
    outcome="success",
    reward=1.0,
)

# Query for similar past experience
results = xp.query("sign in to the site", top_k=3, strategy="success_first")
for trajectory in results:
    print(f"{trajectory.task} ({trajectory.outcome}, reward={trajectory.reward})")
```

### Augment an agent's prompt with past experience

```python
prompt = xp.augment_prompt("fill out a signup form", top_k=3)
print(prompt)
# Output includes the task, relevant past trajectories, and instructions
```

### Export trajectories for LoRA fine-tuning

```python
# Export task-relevant trajectories
count = xp.export_for_finetuning(
    task="login to website",
    output_path="finetune_data.jsonl",
    strategy="full",       # "full", "stepwise", or "outcome"
    format="jsonl",        # "jsonl" or "json"
)
print(f"Wrote {count} training examples")

# Export all successful trajectories
count = xp.export_for_finetuning(output_path="all_success.jsonl")
```

## API

### `AgentXP(storage_path=None, system_prompt=None)`

Top-level facade combining storage, selection, and export.

- **`record(task, steps, outcome, reward=0.0, metadata=None) -> str`** — Store a trajectory. `steps` is a list of dicts with keys `"action"`, `"observation"`, and optionally `"reasoning"`. `outcome` is `"success"`, `"failure"`, or `"partial"`. Returns the trajectory ID.
- **`query(task, top_k=5, strategy="reward", outcome_filter=None, min_similarity=0.0) -> list[Trajectory]`** — Find best past trajectories. `strategy` is `"reward"`, `"success_first"`, `"shortest"`, or `"diverse"`.
- **`export_for_finetuning(task=None, trajectories=None, output_path="finetune_data.jsonl", strategy="full", format="jsonl", top_k=10, selection_strategy="reward") -> int`** — Export trajectories as a fine-tuning dataset. Returns number of examples written.
- **`augment_prompt(task, top_k=3, strategy="success_first") -> str`** — Generate a prompt augmented with relevant past experience.

### `ExperienceStore(storage_path=None)`

Persistent store with similarity-based retrieval.

- **`add(trajectory) -> str`** — Store a trajectory, return its ID.
- **`get(trajectory_id) -> Trajectory | None`** — Retrieve by ID.
- **`remove(trajectory_id) -> bool`** — Remove a trajectory.
- **`list_all() -> list[Trajectory]`** — Return all stored trajectories.
- **`retrieve(query, top_k=5, min_similarity=0.0, outcome_filter=None) -> list[tuple[Trajectory, float]]`** — Similarity search. Returns `(trajectory, score)` tuples sorted by descending similarity.
- **`size`** — Number of stored trajectories (property).

### `TrajectorySelector`

Static methods for selecting from retrieved candidates (`list[tuple[Trajectory, float]]`):

- **`by_reward(candidates, top_k=3, similarity_weight=0.3, reward_weight=0.7)`** — Weighted combination of similarity and reward.
- **`success_first(candidates, top_k=3)`** — Prefer successful outcomes, then reward, then similarity.
- **`shortest_path(candidates, top_k=3, min_similarity=0.0)`** — Prefer fewer steps among successful trajectories.
- **`diverse(candidates, top_k=3)`** — Greedy maximal marginal relevance for action-pattern diversity.

### `LoRAExporter(system_prompt=None)`

Converts trajectories into fine-tuning datasets.

- **`trajectory_to_examples(trajectory, strategy="full") -> list[FineTuneExample]`** — Convert one trajectory. Strategies: `"full"` (entire trajectory as one example), `"stepwise"` (one example per step with accumulated context), `"outcome"` (task + plan summary).
- **`export_dataset(trajectories, output_path, strategy="full", format="jsonl") -> int`** — Write dataset file. Formats: `"jsonl"`, `"json"`.

### Data classes

- **`Step(action, observation, reasoning="", timestamp=0.0)`** — A single action within a trajectory.
- **`Trajectory(task, steps, outcome, reward=0.0, metadata={}, trajectory_id="", created_at=0.0)`** — A complete task execution. Properties: `is_successful`, `length`.
- **`FineTuneExample(system_prompt, user_input, assistant_output)`** — A training example. Methods: `to_chat_format() -> list[dict]`, `to_dict() -> dict`.

### Embedding utilities

- **`compute_embedding(text, vocab) -> list[float]`** — TF-based embedding over a fixed vocabulary.
- **`cosine_similarity(a, b) -> float`** — Cosine similarity between two vectors.

## Architecture

All code lives in a single module `agent_xp.py` (~760 lines):

- **Data structures** (`Step`, `Trajectory`) — Immutable-ish dataclasses representing execution traces.
- **Embedding helpers** (`_tokenize`, `_term_frequencies`, `compute_embedding`, `cosine_similarity`) — Dependency-free TF-based vector representations for similarity search.
- **`ExperienceStore`** — In-memory index with optional JSON file persistence. Rebuilds vocabulary and embeddings lazily when trajectories change.
- **`TrajectorySelector`** — Four static selection strategies operating on `(Trajectory, similarity_score)` candidate lists.
- **`LoRAExporter`** / `FineTuneExample` — Converts trajectories into chat-format training examples with three conversion strategies; exports as JSONL or JSON.
- **`AgentXP`** — Top-level facade composing store, selector, and exporter.

Tests are in `test_agent_xp.py` (~700 lines, pytest).

## License

MIT
