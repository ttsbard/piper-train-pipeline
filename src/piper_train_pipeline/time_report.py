"""Сводный отчёт о времени стадий по JSON-файлам timing-сессий (только чтение).

Суммы — только по записанному ``elapsed_seconds``, без экстраполяции из heartbeat'ов;
«running»-сессия даёт нижнюю границу. Файлы не меняются.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from .common import read_json
from .settings import Settings
from .timing import timing_dir

_CLOCK_DRIFT = timedelta(seconds=2)


def _parse_ts(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None: stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def _num(value: Any) -> Optional[float]:
    return float(value) if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) else None


def _load_sessions(base: str, warnings: List[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    candidates: List[str] = []
    for root, nested in ((os.path.join(base, "project"), False),
                         (os.path.join(base, "voices"), True)):
        if not os.path.isdir(root):
            continue
        for group in sorted(os.listdir(root)):
            group_dir = os.path.join(root, group)
            if nested and os.path.isdir(group_dir):
                candidates.extend(os.path.join(group_dir, n) for n in sorted(os.listdir(group_dir)))
            elif not nested and group.endswith(".json"):
                candidates.append(group_dir)
    seen = set()
    for path in candidates:
        if not path.endswith(".json"):
            continue
        try:
            record = read_json(path)
        except Exception:
            warnings.append(f"Пропущен некорректный файл: {path}")
            continue
        if isinstance(record, dict):
            record = dict(record)
            elapsed = _num(record.get("elapsed_seconds"))
            identifiers = ("session_id", "voice_id", "parent_session_id", "run_id", "dataset_id")
            if (record.get("schema_version") != 1 or elapsed is None or elapsed < 0
                    or not isinstance(record.get("session_id"), str) or not record["session_id"]
                    or not isinstance(record.get("stage"), str) or not record["stage"]
                    or any(record.get(key) is not None and not isinstance(record[key], str) for key in identifiers)
                    or _parse_ts(record.get("started_at_utc")) is None):
                warnings.append(f"Пропущена неподдерживаемая/повреждённая timing-сессия: {path}")
                continue
            if record["session_id"] in seen:
                warnings.append(f"Повтор session_id пропущен: {record['session_id']}")
                continue
            seen.add(record["session_id"])
            record["_path"] = path
            records.append(record)
    return records


def _matches(record: Dict[str, Any], voice_id: Optional[str],
             run_id: Optional[str], dataset_id: Optional[str]) -> bool:
    if voice_id is not None and record.get("voice_id") != voice_id:
        return False
    for key, expected in (("run_id", run_id), ("dataset_id", dataset_id)):
        if expected is not None and record.get(key) != expected:
            return False
    return True


def _interval(record: Dict[str, Any], warnings: List[str]) -> Optional[Tuple[datetime, datetime]]:
    # Интервал сессии, ограниченный записанным elapsed; без экстраполяции.
    start = _parse_ts(record.get("started_at_utc"))
    if start is None:
        return None
    elapsed = _num(record.get("elapsed_seconds"))
    end = _parse_ts(record.get("finished_at_utc")) or _parse_ts(record.get("heartbeat_at_utc"))
    for key in ("heartbeat_at_utc", "finished_at_utc"):
        stamp = _parse_ts(record.get(key))
        if stamp is not None and stamp < start - _CLOCK_DRIFT:
            warnings.append(f"Подозрение на сдвиг часов ({key}): {record.get('session_id')}")
    cap = start + timedelta(seconds=elapsed) if elapsed is not None else None
    if end is not None and cap is not None and abs((end - cap).total_seconds()) > 2:
        warnings.append(f"Подозрение на сдвиг часов относительно monotonic: {record.get('session_id')}")
    if cap is not None:
        end = cap  # Only recorded duration, never time since the last heartbeat.
    end = start if end is None else end  # running без heartbeat: известен только старт
    return (start, max(end, start))


def _union_seconds(intervals: List[Tuple[datetime, datetime]]) -> float:
    total = timedelta()
    last_end: Optional[datetime] = None
    for start, end in sorted(intervals):
        begin = max(start, last_end) if last_end else start
        if end > begin:
            total, last_end = total + (end - begin), end
    return round(total.total_seconds(), 3)


def _summary(records: List[Dict[str, Any]], warnings: List[str],
             excluded_ids: set) -> Dict[str, Any]:
    summary = {
        "total_seconds": 0.0, "train_seconds": 0.0, "failed_seconds": 0.0,
        "interrupted_seconds": 0.0, "incomplete": False,
        "active_seconds": 0.0, "calendar_seconds": 0.0, "overlap_seconds": 0.0,
        "stages": {}, "statuses": {}, "sessions": [],
        "generation": {"elapsed_seconds": 0.0, "audio_seconds": 0.0, "completed_items": 0, "skipped_items": 0, "failed_items": 0, "rtf": None},
    }
    intervals: List[Tuple[datetime, datetime]] = []
    starts, ends = [], []
    for record in records:
        elapsed = _num(record.get("elapsed_seconds")) or 0.0
        stage = str(record.get("stage") or "unknown")
        status = str(record.get("status") or "unknown")
        measured = bool(record.get("measured", True))
        counted = measured and record.get("session_id") not in excluded_ids
        if not measured:
            summary["incomplete"] = True
            warnings.append(f"Сессия без измерения (measured=false) исключена из сумм: {record.get('session_id')}")
        span = {"session_id": record.get("session_id"), "stage": stage, "status": status,
                "elapsed_seconds": elapsed, "measured": measured, "run_id": record.get("run_id"),
                "dataset_id": record.get("dataset_id"), "counted": counted}
        if status == "running":
            span["total_is_lower_bound"] = True
            span["observation"] = "unknown_process_state"
            summary["incomplete"] = True
        for key in ("completed_items", "skipped_items", "failed_items", "audio_seconds", "start_global_step", "end_global_step"):
            if key in record:
                span[key] = record[key]
        summary["sessions"].append(span)
        if not counted:
            continue
        summary["total_seconds"] += elapsed
        if stage == "generate":
            summary["generation"]["elapsed_seconds"] += elapsed
            for key in ("audio_seconds", "completed_items", "skipped_items", "failed_items"):
                summary["generation"][key] += _num(record.get(key)) or 0
        if stage == "train":
            summary["train_seconds"] += elapsed
        if status == "failed":
            summary["failed_seconds"] += elapsed
        if status in ("interrupted", "abandoned"):
            summary["interrupted_seconds"] += elapsed
        summary["stages"][stage] = round(summary["stages"].get(stage, 0.0) + elapsed, 3)
        summary["statuses"][status] = summary["statuses"].get(status, 0) + 1
        interval = _interval(record, warnings)
        if interval:
            intervals.append(interval)
            starts.append(interval[0])
            ends.append(interval[1])
    summary["total_seconds"] = round(summary["total_seconds"], 3)
    summary["train_seconds"] = round(summary["train_seconds"], 3)
    summary["failed_seconds"] = round(summary["failed_seconds"], 3)
    summary["interrupted_seconds"] = round(summary["interrupted_seconds"], 3)
    summary["active_seconds"] = _union_seconds(intervals)
    if starts:
        summary["calendar_seconds"] = round((max(ends) - min(starts)).total_seconds(), 3)
    summary["overlap_seconds"] = round(max(summary["total_seconds"] - summary["active_seconds"], 0.0), 3)
    generated = summary["generation"]
    if generated["audio_seconds"] > 0:
        generated["rtf"] = round(generated["elapsed_seconds"] / generated["audio_seconds"], 4)
    return summary


def _excluded_children(records: List[Dict[str, Any]], warnings: List[str]) -> set:
    """Потомки с измеренным предком, оставшимся после фильтра (любая глубина)."""
    by_id = {r.get("session_id"): r for r in records if r.get("session_id")}
    measured = {r.get("session_id") for r in records if r.get("measured", True)}
    excluded: set = set()
    for record in records:
        seen: set = set()
        current = record
        while current.get("parent_session_id"):
            parent_id = current["parent_session_id"]
            if parent_id in seen:
                break
            seen.add(parent_id)
            parent = by_id.get(parent_id)
            if parent is None:
                break
            if parent_id in measured:
                excluded.add(record.get("session_id"))
                warnings.append(f"Потомок {record.get('session_id')} исключён: учтён измеренный предок {parent_id}")
                break
            current = parent
    return excluded


def summarize(settings: Optional[Settings] = None, voice_id: Optional[str] = None,
              run_id: Optional[str] = None, dataset_id: Optional[str] = None) -> Dict[str, Any]:
    warnings: List[str] = []
    records = [r for r in _load_sessions(timing_dir(settings), warnings)
               if _matches(r, voice_id, run_id, dataset_id)]
    excluded = _excluded_children(records, warnings)
    by_voice: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        if record.get("voice_id"):
            by_voice.setdefault(record["voice_id"], []).append(record)
    voices = {key: _summary(items, warnings, _excluded_children(items, warnings)) for key, items in sorted(by_voice.items())}
    shared = [record for record in records if not record.get("voice_id")]
    project = _summary(records, warnings, excluded)
    if not records:
        warnings.append("История timing-сессий не найдена: точное время не записывалось.")
    return {"voices": voices, "project": project,
            "shared": _summary(shared, warnings, _excluded_children(shared, warnings)),
            "warnings": list(dict.fromkeys(warnings))}


def _format_seconds(value: float) -> str:
    hours, rest = divmod(max(int(round(value)), 0), 3600)
    return f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def _render_text(report: Dict[str, Any]) -> str:
    lines: List[str] = []

    def block(title: str, summary: Dict[str, Any]) -> None:
        lines.append(f"== {title} ==")
        if not summary["sessions"]:
            lines.append("Точное время не записывалось.")
            lines.append("")
            return
        if summary["incomplete"]:
            lines.append("Время неполное: есть нижняя оценка до heartbeat или неизмеренные сессии.")
        if any(session.get("total_is_lower_bound") for session in summary["sessions"]):
            lines.append("Состояние незавершённых процессов не подтверждено; простой после heartbeat не учитывается.")
        rows = [("Всего (сумма сессий)", "total_seconds"), ("Обучение (стадия train)", "train_seconds"),
                ("Ошибки (failed)", "failed_seconds"), ("Активное время без пересечений", "active_seconds"),
                ("Прерванные попытки", "interrupted_seconds"),
                ("Перекрытия сессий", "overlap_seconds"),
                ("Календарная длительность (включая паузы)", "calendar_seconds")]
        lines.extend(f"{label}: {_format_seconds(summary[key])}" for label, key in rows)
        lines.extend(f"Стадия {stage}: {_format_seconds(seconds)}"
                     for stage, seconds in sorted(summary["stages"].items()))
        generation = summary["generation"]
        if generation["rtf"] is not None:
            lines.append(f"Генерация: {int(generation['completed_items'])} новых синтезов, {generation['audio_seconds']:.1f} с аудио, RTF всей стадии {generation['rtf']:.3f}")
        if summary["statuses"]:
            counts = ", ".join(f"{s}: {c}" for s, c in sorted(summary["statuses"].items()))
            lines.append(f"По статусам: {counts}")
        lines.append("")

    for voice, summary in report["voices"].items():
        block(f"Голос: {voice}", summary)
    if report["shared"]["sessions"]:
        block("Общие операции без выбранного голоса", report["shared"])
    block("Проект (все голоса)", report["project"])
    if report["warnings"]:
        lines.append("Предупреждения:")
        lines.extend(f"  - {warning}" for warning in report["warnings"])
    return "\n".join(lines).strip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Сводный отчёт о времени стадий пайплайна (только чтение).")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--voice", help="идентификатор голоса")
    scope.add_argument("--all", action="store_true", help="все голоса и проект")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--run", default=None, help="фильтр по run_id")
    parser.add_argument("--dataset", default=None, help="фильтр по dataset_id")
    args = parser.parse_args(argv)
    report = summarize(voice_id=None if args.all else args.voice, run_id=args.run, dataset_id=args.dataset)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(_render_text(report))
    return 0
