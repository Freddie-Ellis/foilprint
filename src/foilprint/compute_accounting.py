"""Training compute from Slurm's own records, for the submission's methodology record.

Save the scheduler's record on Iridis as one text file:

    sacct -X -S 2026-12-19 -P -o JobID,JobName,State,Elapsed,AllocCPUS,NodeList,Start,End

``read_jobs`` parses it and ``stage_compute`` adds up one training stage. The device unit is one allocated CPU
core, so device-hours are core-hours: each job's elapsed time x its allocated cores. Jobs that timed out or failed
are counted too, since that compute was spent. FluidsBench asks for measured totals, so a stage with an unfinished
job is an error, not an estimate.
"""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

COLUMNS: tuple[str, ...] = ("JobID", "JobName", "State", "Elapsed", "AllocCPUS", "NodeList", "Start", "End")
UNFINISHED: frozenset[str] = frozenset({"RUNNING", "PENDING", "SUSPENDED", "REQUEUED", "COMPLETING"})


class SlurmJob(BaseModel):
    """One job, or one task of a job array."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    name: str
    state: str
    elapsed_s: int
    cores: int
    node: str
    start: datetime | None  # None for a job that never started
    end: datetime | None

    @property
    def core_hours(self) -> float:
        return self.elapsed_s * self.cores / 3600


class StageCompute(BaseModel):
    """Totals over every job of one training stage."""

    jobs: int
    states: dict[str, int]
    nodes: list[str]
    core_hours: float
    span_hours: float  # first start to last end, including any gap between submissions
    active_hours: float  # time with at least one of the jobs running
    max_concurrent_cores: int
    cores_per_job: int | None  # None if it varied


def parse_elapsed(text: str) -> int:
    """Seconds from sacct's ``[days-]HH:MM:SS``."""
    days, _, clock = text.rpartition("-")
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return int(days or 0) * 86400 + hours * 3600 + minutes * 60 + seconds


def _time(text: str) -> datetime | None:
    return None if text in ("", "None", "Unknown") else datetime.fromisoformat(text)


def read_jobs(path: Path) -> list[SlurmJob]:
    """Every job in a saved ``sacct -X -P`` table."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f, delimiter="|")
        missing = set(COLUMNS) - set(rows.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing sacct columns {sorted(missing)}")
        return [SlurmJob(job_id=r["JobID"], name=r["JobName"], state=r["State"].split()[0],  # "CANCELLED by 123"
                         elapsed_s=parse_elapsed(r["Elapsed"]), cores=int(r["AllocCPUS"]), node=r["NodeList"],
                         start=_time(r["Start"]), end=_time(r["End"])) for r in rows]


def _peak_and_active(jobs: list[SlurmJob]) -> tuple[int, float]:
    """Most cores allocated at once, and the hours during which any job ran."""
    events = sorted([(j.start, j.cores) for j in jobs if j.start] + [(j.end, -j.cores) for j in jobs if j.end])
    cores = peak = 0
    active = 0.0
    previous = events[0][0]
    for when, change in events:  # at equal times, ends (negative) sort before starts
        if cores > 0:
            active += (when - previous).total_seconds()
        cores += change
        peak = max(peak, cores)
        previous = when
    return peak, active / 3600


def stage_compute(jobs: list[SlurmJob], name: str) -> StageCompute:
    """Totals for the jobs called ``name``; jobs that never ran are left out."""
    named = [j for j in jobs if j.name == name]
    unfinished = [j.job_id for j in named if j.state in UNFINISHED]
    if unfinished:
        raise ValueError(f"{name} jobs still unfinished: {unfinished}; save sacct again once they end")
    ran = [j for j in named if j.elapsed_s > 0]
    if not ran:
        raise ValueError(f"no {name} job ran")
    undated = [j.job_id for j in ran if j.start is None or j.end is None]
    if undated:
        raise ValueError(f"{name} jobs without a start or end time: {undated}")
    peak, active = _peak_and_active(ran)
    span = max(j.end for j in ran if j.end) - min(j.start for j in ran if j.start)
    sizes = {j.cores for j in ran}
    return StageCompute(
        jobs=len(ran), states=dict(Counter(j.state for j in ran)), nodes=sorted({j.node for j in ran}),
        core_hours=sum(j.core_hours for j in ran), span_hours=span.total_seconds() / 3600, active_hours=active,
        max_concurrent_cores=peak, cores_per_job=sizes.pop() if len(sizes) == 1 else None,
    )
