"""Тесты сводного отчёта времени (time_report) на временных fixture-файлах."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from piper_train_pipeline import time_report


def _session(session_id: str, stage: str, status: str = "completed",
             elapsed: float = 0.0, start: str = "2026-12-01T10:00:00+00:00",
             end: str | None = None, **fields) -> dict:
    record = {
        "schema_version": 1,
        "session_id": session_id,
        "stage": stage,
        "status": status,
        "voice_id": None,
        "elapsed_seconds": elapsed,
        "started_at_utc": start,
        "heartbeat_at_utc": end or start,
        "finished_at_utc": end,
        "measured": True,
    }
    record.update(fields)
    return record


def _write(tmp_path, voice: str | None, record: dict) -> None:
    subdir = tmp_path / "voices" / (voice or "_")
    if voice is None:
        subdir = tmp_path / "project"
    subdir.mkdir(parents=True, exist_ok=True)
    (subdir / f"{record['session_id']}.json").write_text(
        json.dumps(record), encoding="utf-8"
    )


@pytest.fixture
def timing_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TIMING_DIR", str(tmp_path))
    return tmp_path


def test_paused_train_sum_not_calendar(timing_env):
    # две train-сессии по 600с с паузой 1 час между ними
    _write(timing_env, "v1", _session("s1", "train", elapsed=600,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:10:00+00:00", voice_id="v1"))
    _write(timing_env, "v1", _session("s2", "train", elapsed=600,
                                      start="2026-12-01T11:10:00+00:00",
                                      end="2026-12-01T11:20:00+00:00", voice_id="v1"))
    report = time_report.summarize(voice_id="v1")
    voice = report["voices"]["v1"]
    assert voice["total_seconds"] == 1200.0
    assert voice["train_seconds"] == 1200.0
    assert voice["active_seconds"] == 1200.0
    # календарный интервал включает часовую паузу
    assert voice["calendar_seconds"] == 4800.0
    assert voice["overlap_seconds"] == 0.0


def test_overlapping_union(timing_env):
    # перекрывающиеся сессии разных стадий: активное время = объединение
    _write(timing_env, "v1", _session("s1", "prepare", elapsed=600,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:10:00+00:00", voice_id="v1"))
    _write(timing_env, "v1", _session("s2", "train", elapsed=600,
                                      start="2026-12-01T10:05:00+00:00",
                                      end="2026-12-01T10:15:00+00:00", voice_id="v1"))
    report = time_report.summarize(voice_id="v1")
    voice = report["voices"]["v1"]
    assert voice["total_seconds"] == 1200.0  # суммы складываются
    assert voice["active_seconds"] == 900.0  # объединение интервалов
    assert voice["overlap_seconds"] == 300.0


def test_child_excluded_when_measured_parent_present(timing_env):
    _write(timing_env, "v1", _session("parent", "train", elapsed=600,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:10:00+00:00", voice_id="v1"))
    _write(timing_env, "v1", _session("child", "train", elapsed=600,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:10:00+00:00",
                                      parent_session_id="parent", voice_id="v1"))
    # внук: предок через поколение (детекция не только прямого родителя)
    _write(timing_env, "v1", _session("grandchild", "export", elapsed=60,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:01:00+00:00",
                                      parent_session_id="child", voice_id="v1"))
    report = time_report.summarize(voice_id="v1")
    voice = report["voices"]["v1"]
    assert voice["total_seconds"] == 600.0  # двойной счёт исключён
    assert any("grandchild" in w for w in report["warnings"])
    counted = {s["session_id"]: s["counted"] for s in voice["sessions"]}
    assert counted == {"parent": True, "child": False, "grandchild": False}


def test_child_kept_without_parent(timing_env):
    _write(timing_env, "v1", _session("child", "train", elapsed=300,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:05:00+00:00",
                                      parent_session_id="missing", voice_id="v1"))
    report = time_report.summarize(voice_id="v1")
    assert report["voices"]["v1"]["total_seconds"] == 300.0


def test_remote_stale_running_is_lower_bound(timing_env):
    # «running»-сессия с устаревшим heartbeat: не экстраполируем, не объявляем мёртвой
    _write(timing_env, "v1", _session("run1", "train", status="running", elapsed=120,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:02:00+00:00",
                                      heartbeat_at_utc="2026-12-01T10:02:00+00:00",
                                      voice_id="v1", host_id="remote-gpu", pid=999))
    report = time_report.summarize(voice_id="v1")
    voice = report["voices"]["v1"]
    assert voice["total_seconds"] == 120.0  # нижняя граница по записанному elapsed
    span = voice["sessions"][0]
    assert span["total_is_lower_bound"] is True
    assert span["status"] == "running"
    assert voice["active_seconds"] == 120.0


def test_invalid_json_skipped(timing_env):
    _write(timing_env, "v1", _session("ok", "train", elapsed=60,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:01:00+00:00", voice_id="v1"))
    broken = timing_env / "voices" / "v1" / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    report = time_report.summarize(voice_id="v1")
    assert report["voices"]["v1"]["total_seconds"] == 60.0
    assert any("broken.json" in w for w in report["warnings"])


def test_missing_history_phrase(timing_env):
    report = time_report.summarize(voice_id="nobody")
    assert report["project"]["total_seconds"] == 0.0
    assert not report["project"]["sessions"]
    assert any("точное время не записывалось" in w for w in report["warnings"])
    text = time_report._render_text(report)
    assert "точное время не записывалось" in text


def test_unmeasured_excluded_but_warned(timing_env):
    record = _session("unm", "train", elapsed=500,
                      start="2026-12-01T10:00:00+00:00",
                      end="2026-12-01T10:05:00+00:00", voice_id="v1")
    record["measured"] = False
    _write(timing_env, "v1", record)
    _write(timing_env, "v1", _session("ok", "train", elapsed=100,
                                      start="2026-12-01T11:00:00+00:00",
                                      end="2026-12-01T11:01:00+00:00", voice_id="v1"))
    report = time_report.summarize(voice_id="v1")
    voice = report["voices"]["v1"]
    assert voice["total_seconds"] == 100.0
    assert any("unm" in w for w in report["warnings"])
    counted = {s["session_id"]: s["counted"] for s in voice["sessions"]}
    assert counted == {"unm": False, "ok": True}


def test_voice_isolation_and_filters(timing_env):
    _write(timing_env, "v1", _session("a", "train", elapsed=100,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:01:00+00:00",
                                      voice_id="v1", run_id="r1", dataset_id="d1"))
    _write(timing_env, "v2", _session("b", "train", elapsed=200,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:03:00+00:00",
                                      voice_id="v2", run_id="r2", dataset_id="d1"))
    _write(timing_env, None, _session("proj", "export", elapsed=50,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:00:50+00:00"))
    only_v1 = time_report.summarize(voice_id="v1")
    assert set(only_v1["voices"]) == {"v1"}
    assert only_v1["project"]["total_seconds"] == 100.0
    by_run = time_report.summarize(run_id="r2")
    assert set(by_run["voices"]) == {"v2"}
    by_dataset = time_report.summarize(dataset_id="d1")
    assert by_dataset["project"]["total_seconds"] == 300.0  # оба голоса
    everything = time_report.summarize()
    assert everything["project"]["total_seconds"] == 350.0  # включая project-сессию


def test_clock_drift_warning(timing_env):
    _write(timing_env, "v1", _session("drift", "train", elapsed=600,
                                      start="2026-12-01T10:10:00+00:00",
                                      end="2026-12-01T10:20:00+00:00",
                                      heartbeat_at_utc="2026-12-01T10:00:00+00:00",
                                      voice_id="v1"))
    report = time_report.summarize(voice_id="v1")
    assert any("сдвиг часов" in w for w in report["warnings"])


def test_cli_json_and_text(timing_env, capsys):
    _write(timing_env, "v1", _session("a", "train", elapsed=90,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:01:30+00:00",
                                      voice_id="v1", run_id="r1"))
    assert time_report.main(["--voice", "v1", "--format", "json", "--run", "r1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["voices"]["v1"]["total_seconds"] == 90.0
    assert time_report.main(["--all"]) == 0
    text = capsys.readouterr().out
    assert "Голос: v1" in text and "Стадия train" in text


def test_cli_requires_voice_or_all(timing_env):
    with pytest.raises(SystemExit):
        time_report.main([])


def test_nonfinite_or_unknown_schema_is_not_summed(timing_env):
    _write(timing_env, "v1", _session("nan", "train", elapsed=float("nan"), voice_id="v1"))
    _write(timing_env, "v1", _session("future", "train", elapsed=60, voice_id="v1", schema_version=99))
    report = time_report.summarize()
    assert report["project"]["total_seconds"] == 0
    assert len(report["warnings"]) >= 2


def test_clock_change_does_not_appear_as_parallel_overlap(timing_env):
    _write(timing_env, "v1", _session("clock", "train", elapsed=60, voice_id="v1",
                                     end="2026-12-01T10:00:10+00:00"))
    report = time_report.summarize()
    assert report["voices"]["v1"]["active_seconds"] == 60
    assert report["voices"]["v1"]["overlap_seconds"] == 0
    assert any("сдвиг часов" in item for item in report["warnings"])


def test_unknown_running_is_explicit_in_text(timing_env, capsys):
    _write(timing_env, "v1", _session("running", "train", status="running", elapsed=30, voice_id="v1"))
    time_report.main(["--voice", "v1"])
    text = capsys.readouterr().out
    assert "нижняя оценка" in text and "не подтверждено" in text


def test_shared_parent_does_not_hide_individual_voice_cost(timing_env):
    _write(timing_env, None, _session("overall", "prepare", elapsed=100))
    _write(timing_env, "alice", _session("child", "generate", elapsed=60, voice_id="alice", parent_session_id="overall"))
    report = time_report.summarize()
    assert report["voices"]["alice"]["total_seconds"] == 60
    assert report["project"]["total_seconds"] == 100
    assert report["shared"]["total_seconds"] == 100


def test_interrupted_time_and_generation_counters_visible(timing_env):
    _write(timing_env, "v1", _session("stopped", "generate", status="interrupted", elapsed=10,
                                     voice_id="v1", completed_items=2, skipped_items=3, audio_seconds=5))
    voice = time_report.summarize()["voices"]["v1"]
    assert voice["interrupted_seconds"] == 10
    assert voice["sessions"][0]["completed_items"] == 2
    assert voice["sessions"][0]["skipped_items"] == 3
    assert voice["generation"]["rtf"] == 2
    assert voice["generation"]["completed_items"] == 2


def test_files_not_mutated(timing_env):
    _write(timing_env, "v1", _session("a", "train", elapsed=10,
                                      start="2026-12-01T10:00:00+00:00",
                                      end="2026-12-01T10:00:10+00:00", voice_id="v1"))
    path = timing_env / "voices" / "v1" / "a.json"
    before = path.read_text(encoding="utf-8")
    time_report.summarize(voice_id="v1")
    assert path.read_text(encoding="utf-8") == before
