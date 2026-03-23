"""Tests for agent-xp experience learning framework."""

import json
import math
import tempfile
from pathlib import Path

import pytest

from agent_xp import (
    Step,
    Trajectory,
    ExperienceStore,
    TrajectorySelector,
    LoRAExporter,
    FineTuneExample,
    AgentXP,
    compute_embedding,
    cosine_similarity,
    _tokenize,
    _term_frequencies,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_step(action="click button", observation="button clicked", reasoning=""):
    return Step(action=action, observation=observation, reasoning=reasoning)


def make_trajectory(
    task="login to dashboard",
    steps=None,
    outcome="success",
    reward=1.0,
    metadata=None,
):
    if steps is None:
        steps = [
            make_step("navigate to login page", "login page displayed"),
            make_step("enter credentials", "credentials accepted"),
            make_step("click submit", "dashboard loaded"),
        ]
    return Trajectory(
        task=task,
        steps=steps,
        outcome=outcome,
        reward=reward,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Step tests
# ---------------------------------------------------------------------------

class TestStep:
    def test_creation(self):
        s = Step(action="click", observation="clicked")
        assert s.action == "click"
        assert s.observation == "clicked"
        assert s.reasoning == ""
        assert s.timestamp > 0

    def test_with_reasoning(self):
        s = Step(action="click", observation="clicked", reasoning="button was visible")
        assert s.reasoning == "button was visible"


# ---------------------------------------------------------------------------
# Trajectory tests
# ---------------------------------------------------------------------------

class TestTrajectory:
    def test_auto_id(self):
        t = make_trajectory()
        assert len(t.trajectory_id) == 16
        assert t.trajectory_id.isalnum()

    def test_is_successful(self):
        assert make_trajectory(outcome="success").is_successful is True
        assert make_trajectory(outcome="failure").is_successful is False
        assert make_trajectory(outcome="partial").is_successful is False

    def test_length(self):
        t = make_trajectory()
        assert t.length == 3

    def test_unique_ids(self):
        t1 = make_trajectory(task="task A")
        t2 = make_trajectory(task="task B")
        assert t1.trajectory_id != t2.trajectory_id

    def test_custom_id_preserved(self):
        t = Trajectory(
            task="test",
            steps=[make_step()],
            outcome="success",
            trajectory_id="custom_id_123",
        )
        assert t.trajectory_id == "custom_id_123"


# ---------------------------------------------------------------------------
# Embedding / similarity tests
# ---------------------------------------------------------------------------

class TestEmbeddings:
    def test_tokenize_basic(self):
        tokens = _tokenize("Hello, World! This is a test.")
        assert tokens == ["hello", "world", "this", "is", "a", "test"]

    def test_tokenize_empty(self):
        assert _tokenize("") == []

    def test_term_frequencies(self):
        tf = _term_frequencies(["a", "b", "a", "a"])
        assert tf["a"] == pytest.approx(0.75)
        assert tf["b"] == pytest.approx(0.25)

    def test_term_frequencies_empty(self):
        assert _term_frequencies([]) == {}

    def test_compute_embedding(self):
        vocab = ["cat", "dog", "fish"]
        emb = compute_embedding("the cat and the dog", vocab)
        assert len(emb) == 3
        assert emb[0] > 0  # "cat" present
        assert emb[1] > 0  # "dog" present
        assert emb[2] == 0  # "fish" absent

    def test_cosine_similarity_identical(self):
        v = [1.0, 2.0, 3.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_cosine_similarity_orthogonal(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_cosine_similarity_zero_vector(self):
        assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == pytest.approx(0.0)

    def test_cosine_similarity_length_mismatch(self):
        with pytest.raises(ValueError, match="length mismatch"):
            cosine_similarity([1.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# ExperienceStore tests
# ---------------------------------------------------------------------------

class TestExperienceStore:
    def test_add_and_get(self):
        store = ExperienceStore()
        t = make_trajectory()
        tid = store.add(t)
        retrieved = store.get(tid)
        assert retrieved is not None
        assert retrieved.task == t.task
        assert retrieved.trajectory_id == tid

    def test_get_nonexistent(self):
        store = ExperienceStore()
        assert store.get("nonexistent") is None

    def test_remove(self):
        store = ExperienceStore()
        t = make_trajectory()
        tid = store.add(t)
        assert store.remove(tid) is True
        assert store.get(tid) is None
        assert store.size == 0

    def test_remove_nonexistent(self):
        store = ExperienceStore()
        assert store.remove("nonexistent") is False

    def test_list_all(self):
        store = ExperienceStore()
        store.add(make_trajectory(task="A"))
        store.add(make_trajectory(task="B"))
        all_trajs = store.list_all()
        assert len(all_trajs) == 2
        tasks = {t.task for t in all_trajs}
        assert tasks == {"A", "B"}

    def test_size(self):
        store = ExperienceStore()
        assert store.size == 0
        store.add(make_trajectory())
        assert store.size == 1

    def test_retrieve_basic(self):
        store = ExperienceStore()
        store.add(make_trajectory(task="login to the website dashboard"))
        store.add(make_trajectory(task="delete all user records from database"))
        store.add(make_trajectory(task="sign in to admin panel"))

        results = store.retrieve("login to the admin dashboard", top_k=2)
        assert len(results) <= 2
        # All results should be (Trajectory, float) tuples
        for traj, sim in results:
            assert isinstance(traj, Trajectory)
            assert isinstance(sim, float)

    def test_retrieve_empty_store(self):
        store = ExperienceStore()
        results = store.retrieve("anything")
        assert results == []

    def test_retrieve_with_outcome_filter(self):
        store = ExperienceStore()
        store.add(make_trajectory(task="setup server", outcome="success"))
        store.add(make_trajectory(task="setup server config", outcome="failure"))

        successes = store.retrieve("setup server", outcome_filter="success")
        for traj, _ in successes:
            assert traj.outcome == "success"

    def test_retrieve_min_similarity(self):
        store = ExperienceStore()
        store.add(make_trajectory(task="login page testing"))
        store.add(make_trajectory(task="completely unrelated database migration"))

        results = store.retrieve("login page", min_similarity=0.5)
        for _, sim in results:
            assert sim >= 0.5

    def test_retrieve_similarity_ordering(self):
        store = ExperienceStore()
        store.add(make_trajectory(task="navigate to login page and enter credentials"))
        store.add(make_trajectory(task="restart the database server"))
        store.add(make_trajectory(task="login to the website with username and password"))

        results = store.retrieve("login with credentials", top_k=3)
        if len(results) >= 2:
            sims = [s for _, s in results]
            assert sims == sorted(sims, reverse=True)

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "store.json"

            # Write
            store1 = ExperienceStore(storage_path=path)
            t = make_trajectory(task="persistent task", reward=0.8)
            tid = store1.add(t)

            # Read in new instance
            store2 = ExperienceStore(storage_path=path)
            loaded = store2.get(tid)
            assert loaded is not None
            assert loaded.task == "persistent task"
            assert loaded.reward == pytest.approx(0.8)
            assert loaded.length == 3

    def test_persistence_multiple_trajectories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "store.json"
            store = ExperienceStore(storage_path=path)
            store.add(make_trajectory(task="task 1"))
            store.add(make_trajectory(task="task 2"))
            store.add(make_trajectory(task="task 3"))

            store2 = ExperienceStore(storage_path=path)
            assert store2.size == 3


# ---------------------------------------------------------------------------
# TrajectorySelector tests
# ---------------------------------------------------------------------------

class TestTrajectorySelector:
    def _candidates(self):
        """Build a set of candidates with varying rewards and outcomes."""
        return [
            (make_trajectory(task="A", outcome="success", reward=0.9), 0.8),
            (make_trajectory(task="B", outcome="failure", reward=0.2), 0.9),
            (make_trajectory(task="C", outcome="success", reward=0.5), 0.7),
            (make_trajectory(task="D", outcome="partial", reward=0.6), 0.6),
        ]

    def test_by_reward_basic(self):
        candidates = self._candidates()
        selected = TrajectorySelector.by_reward(candidates, top_k=2)
        assert len(selected) == 2
        # Highest reward should be first (reward=0.9)
        assert selected[0].task == "A"

    def test_by_reward_empty(self):
        assert TrajectorySelector.by_reward([], top_k=3) == []

    def test_success_first(self):
        candidates = self._candidates()
        selected = TrajectorySelector.success_first(candidates, top_k=2)
        assert len(selected) == 2
        # Both should be successful
        assert all(t.is_successful for t in selected)

    def test_success_first_empty(self):
        assert TrajectorySelector.success_first([]) == []

    def test_shortest_path(self):
        short = make_trajectory(
            task="short",
            steps=[make_step()],
            outcome="success",
            reward=0.5,
        )
        long = make_trajectory(
            task="long",
            steps=[make_step() for _ in range(10)],
            outcome="success",
            reward=0.9,
        )
        candidates = [(short, 0.8), (long, 0.9)]
        selected = TrajectorySelector.shortest_path(candidates, top_k=1)
        assert len(selected) == 1
        assert selected[0].task == "short"

    def test_shortest_path_empty(self):
        assert TrajectorySelector.shortest_path([]) == []

    def test_diverse(self):
        # Make trajectories with different action patterns
        t1 = make_trajectory(
            task="A",
            steps=[make_step("click"), make_step("type")],
        )
        t2 = make_trajectory(
            task="B",
            steps=[make_step("click"), make_step("type")],  # same actions as t1
        )
        t3 = make_trajectory(
            task="C",
            steps=[make_step("scroll"), make_step("drag")],  # different actions
        )
        candidates = [(t1, 0.9), (t2, 0.85), (t3, 0.7)]
        selected = TrajectorySelector.diverse(candidates, top_k=2)
        assert len(selected) == 2
        tasks = {t.task for t in selected}
        # Should pick t1 (highest sim) and t3 (most diverse), not t2 (similar to t1)
        assert "A" in tasks
        assert "C" in tasks

    def test_diverse_empty(self):
        assert TrajectorySelector.diverse([]) == []

    def test_diverse_fewer_than_top_k(self):
        candidates = [(make_trajectory(task="only"), 0.9)]
        selected = TrajectorySelector.diverse(candidates, top_k=5)
        assert len(selected) == 1


# ---------------------------------------------------------------------------
# LoRAExporter tests
# ---------------------------------------------------------------------------

class TestLoRAExporter:
    def _trajectory(self):
        return make_trajectory(
            task="find the search button",
            steps=[
                Step(action="scan page", observation="page elements listed", reasoning="need to find button"),
                Step(action="click search", observation="search opened"),
            ],
            outcome="success",
            reward=1.0,
        )

    def test_full_strategy(self):
        exporter = LoRAExporter()
        examples = exporter.trajectory_to_examples(self._trajectory(), strategy="full")
        assert len(examples) == 1
        ex = examples[0]
        assert "find the search button" in ex.user_input
        assert "scan page" in ex.assistant_output
        assert "click search" in ex.assistant_output
        assert "Outcome: success" in ex.assistant_output

    def test_stepwise_strategy(self):
        exporter = LoRAExporter()
        examples = exporter.trajectory_to_examples(self._trajectory(), strategy="stepwise")
        assert len(examples) == 2
        # First example should contain the task
        assert "find the search button" in examples[0].user_input
        # Second example should contain context from first step
        assert "scan page" in examples[1].user_input

    def test_outcome_strategy(self):
        exporter = LoRAExporter()
        examples = exporter.trajectory_to_examples(self._trajectory(), strategy="outcome")
        assert len(examples) == 1
        ex = examples[0]
        assert "scan page" in ex.assistant_output
        assert "Outcome: success" in ex.assistant_output

    def test_unknown_strategy_raises(self):
        exporter = LoRAExporter()
        with pytest.raises(ValueError, match="Unknown strategy"):
            exporter.trajectory_to_examples(self._trajectory(), strategy="bogus")

    def test_to_chat_format(self):
        ex = FineTuneExample(
            system_prompt="sys",
            user_input="hello",
            assistant_output="world",
        )
        messages = ex.to_chat_format()
        assert len(messages) == 3
        assert messages[0] == {"role": "system", "content": "sys"}
        assert messages[1] == {"role": "user", "content": "hello"}
        assert messages[2] == {"role": "assistant", "content": "world"}

    def test_to_chat_format_no_system(self):
        ex = FineTuneExample(system_prompt="", user_input="hi", assistant_output="bye")
        messages = ex.to_chat_format()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"

    def test_export_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "train.jsonl"
            exporter = LoRAExporter()
            count = exporter.export_dataset(
                [self._trajectory()],
                output_path=path,
                strategy="full",
                format="jsonl",
            )
            assert count == 1
            lines = path.read_text().strip().split("\n")
            assert len(lines) == 1
            record = json.loads(lines[0])
            assert "messages" in record

    def test_export_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "train.json"
            exporter = LoRAExporter()
            count = exporter.export_dataset(
                [self._trajectory()],
                output_path=path,
                strategy="stepwise",
                format="json",
            )
            assert count == 2  # stepwise produces 2 examples for 2 steps
            data = json.loads(path.read_text())
            assert isinstance(data, list)
            assert len(data) == 2

    def test_export_unknown_format_raises(self):
        exporter = LoRAExporter()
        with pytest.raises(ValueError, match="Unknown format"):
            exporter.export_dataset(
                [self._trajectory()],
                output_path="/dev/null",
                format="csv",
            )

    def test_custom_system_prompt(self):
        exporter = LoRAExporter(system_prompt="Custom prompt")
        examples = exporter.trajectory_to_examples(self._trajectory())
        assert examples[0].system_prompt == "Custom prompt"


# ---------------------------------------------------------------------------
# AgentXP facade tests
# ---------------------------------------------------------------------------

class TestAgentXP:
    def test_record_and_query(self):
        xp = AgentXP()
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
        xp.record(
            task="delete database records",
            steps=[
                {"action": "connect to db", "observation": "connected"},
                {"action": "run delete query", "observation": "records deleted"},
            ],
            outcome="success",
            reward=0.5,
        )

        results = xp.query("login to the site", top_k=1, strategy="reward")
        assert len(results) == 1
        assert "login" in results[0].task.lower()

    def test_record_with_reasoning(self):
        xp = AgentXP()
        tid = xp.record(
            task="debug error",
            steps=[
                {
                    "action": "read logs",
                    "observation": "error found",
                    "reasoning": "logs are the first place to check",
                },
            ],
            outcome="success",
        )
        t = xp.store.get(tid)
        assert t is not None
        assert t.steps[0].reasoning == "logs are the first place to check"

    def test_query_strategies(self):
        xp = AgentXP()
        for i in range(5):
            xp.record(
                task=f"setup server configuration variant {i}",
                steps=[{"action": f"step_{i}", "observation": f"done_{i}"}],
                outcome="success" if i % 2 == 0 else "failure",
                reward=i * 0.2,
            )

        for strategy in ("reward", "success_first", "shortest", "diverse"):
            results = xp.query("setup server", top_k=2, strategy=strategy)
            assert len(results) <= 2

    def test_query_unknown_strategy_raises(self):
        xp = AgentXP()
        xp.record(
            task="test",
            steps=[{"action": "a", "observation": "o"}],
            outcome="success",
        )
        with pytest.raises(ValueError, match="Unknown strategy"):
            xp.query("test", strategy="unknown")

    def test_export_for_finetuning_with_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "ft.jsonl"
            xp = AgentXP()
            xp.record(
                task="navigate website",
                steps=[
                    {"action": "click link", "observation": "page loaded"},
                ],
                outcome="success",
                reward=1.0,
            )
            count = xp.export_for_finetuning(
                task="navigate website",
                output_path=path,
                strategy="full",
            )
            assert count >= 1
            assert path.exists()

    def test_export_for_finetuning_all_successful(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "ft.jsonl"
            xp = AgentXP()
            xp.record(
                task="good task",
                steps=[{"action": "do", "observation": "done"}],
                outcome="success",
            )
            xp.record(
                task="bad task",
                steps=[{"action": "fail", "observation": "error"}],
                outcome="failure",
            )
            count = xp.export_for_finetuning(output_path=path)
            assert count == 1  # only successful

    def test_export_with_explicit_trajectories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "ft.jsonl"
            xp = AgentXP()
            t = make_trajectory()
            count = xp.export_for_finetuning(
                trajectories=[t],
                output_path=path,
            )
            assert count == 1

    def test_augment_prompt(self):
        xp = AgentXP()
        xp.record(
            task="fill out registration form",
            steps=[
                {"action": "find form", "observation": "form found"},
                {"action": "fill fields", "observation": "fields filled"},
                {"action": "submit", "observation": "registered"},
            ],
            outcome="success",
            reward=1.0,
        )

        prompt = xp.augment_prompt("fill out a signup form")
        assert "fill out a signup form" in prompt
        assert "Experience" in prompt
        assert "success" in prompt

    def test_augment_prompt_no_experience(self):
        xp = AgentXP()
        prompt = xp.augment_prompt("brand new task")
        assert "No relevant past experience found" in prompt
        assert "brand new task" in prompt

    def test_persistence_via_facade(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "xp.json"

            xp1 = AgentXP(storage_path=path)
            tid = xp1.record(
                task="persistent",
                steps=[{"action": "a", "observation": "o"}],
                outcome="success",
            )

            xp2 = AgentXP(storage_path=path)
            assert xp2.store.get(tid) is not None
            assert xp2.store.size == 1

    def test_outcome_filter(self):
        xp = AgentXP()
        xp.record(
            task="deploy app to server",
            steps=[{"action": "deploy", "observation": "deployed"}],
            outcome="success",
            reward=1.0,
        )
        xp.record(
            task="deploy app to production server",
            steps=[{"action": "deploy", "observation": "failed"}],
            outcome="failure",
            reward=0.0,
        )

        results = xp.query(
            "deploy app", top_k=5, strategy="reward", outcome_filter="failure"
        )
        for t in results:
            assert t.outcome == "failure"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_steps_trajectory(self):
        t = Trajectory(task="empty", steps=[], outcome="failure")
        assert t.length == 0
        assert not t.is_successful

    def test_single_step_trajectory(self):
        t = Trajectory(
            task="one step",
            steps=[make_step()],
            outcome="success",
        )
        assert t.length == 1

    def test_store_retrieve_after_remove(self):
        store = ExperienceStore()
        t1 = make_trajectory(task="keep this")
        t2 = make_trajectory(task="remove this")
        id1 = store.add(t1)
        id2 = store.add(t2)
        store.remove(id2)

        results = store.retrieve("keep this", top_k=5)
        tids = {t.trajectory_id for t, _ in results}
        assert id1 in tids
        assert id2 not in tids

    def test_finetune_example_to_dict(self):
        ex = FineTuneExample(
            system_prompt="sys",
            user_input="in",
            assistant_output="out",
        )
        d = ex.to_dict()
        assert d["system_prompt"] == "sys"
        assert d["user_input"] == "in"
        assert d["assistant_output"] == "out"

    def test_large_store_retrieval(self):
        store = ExperienceStore()
        for i in range(50):
            store.add(make_trajectory(
                task=f"task variant {i} with keywords alpha beta gamma",
                reward=i / 50.0,
            ))
        results = store.retrieve("alpha beta gamma", top_k=5)
        assert len(results) == 5
        # Scores should be descending
        sims = [s for _, s in results]
        assert sims == sorted(sims, reverse=True)
