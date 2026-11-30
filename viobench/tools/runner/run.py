"""`viobench evaluate`: run a solution .wasm over episodes, meter it, score it, write a report.

Inputs may be episodes on disk or in the conta cache (`datasets.sources.episodes`: paths and conta hashes) or fresh
episodes from the simulator (`datasets.generate.simulation.simulate`); the runner does not care, and reads frames one at
a time either way.
"""
import json
import platform
import time
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from .. import abi
from .engine import WASMTIME_VERSION, Engine
from .metrics import evaluate_trajectory
from .sandbox import STDERR_FILE, Limits, Sandbox, SandboxError, SandboxTrap, tail
from .score import write_estimates


@dataclass
class EpisodeReport:
    hash: str | None  # the sha1 of the episode's archive, its identity (Episode.hash); None for one without an archive
    frames: int
    frames_attempted: int  # includes a failing step, excludes unattempted frames after the failure
    duration_s: float  # first to last frame
    completed: bool  # all frames were fed; otherwise missing states are scored as origin/identity with zero twist
    failure: str | None  # why it ended early: init failed, a step failed or returned an unusable state, a trap
    fuel_init: int
    fuel_per_frame_max: int
    fuel_per_frame_median: float
    fuel_per_frame_p95: float
    fuel_per_frame_p99: float
    fuel_per_frame_mean: float
    fuel_total: int
    wall_init_s: float
    wall_per_frame_median_ms: float
    wall_per_frame_p95_ms: float
    metrics: dict
    stderr_tail: str = ""

    def as_dict(self):
        return asdict(self)


POOLED_FUEL_FIELDS = ("fuel_per_frame_median", "fuel_per_frame_p95", "fuel_per_frame_p99")


def fuel_statistics(fuel):
    """Statistics over actual attempted frames; no samples are added for unprocessed frames or init failures."""
    median, p95, p99 = np.percentile(fuel, [50, 95, 99]) if fuel.size else (0.0, 0.0, 0.0)
    return {
        "frames_attempted": int(fuel.size),
        "fuel_per_frame_max": int(fuel.max(initial=0)),
        "fuel_per_frame_mean": float(fuel.mean()) if fuel.size else 0.0,
        "fuel_per_frame_median": float(median),
        "fuel_per_frame_p95": float(p95),
        "fuel_per_frame_p99": float(p99),
        "fuel_total": int(fuel.sum()),
    }


def run_episode(wasm_path, episode, engine, limits, log_dir):
    """Returns (EpisodeReport, estimates (N, 13) with NaN rows after failure, fuel for attempted frames)."""
    estimates = np.full((episode.num_frames, abi.STATE_VALUES), np.nan)
    fuel = np.zeros(episode.num_frames)
    wall = np.zeros(episode.num_frames)
    failure = None
    completed = False
    fuel_init = 0
    wall_init = 0.0
    fed = 0
    try:
        sandbox = Sandbox(wasm_path, engine, limits=limits, log_dir=log_dir)
        config, frames = episode.adapt(sandbox.resolution)
        sandbox.init(config)
        fuel_init, wall_init = sandbox.init_fuel, sandbox.init_wall_seconds
        for index, (t, frame, imu) in enumerate(episode.steps(frames)):
            fed = index + 1
            try:
                result = sandbox.step(t, frame, imu)
            except SandboxError as error:
                fuel[index], wall[index] = error.fuel, error.wall_seconds
                raise
            fuel[index], wall[index] = result.fuel, result.wall_seconds
            estimates[index] = np.concatenate([result.pose, result.twist])
        completed = True
    except SandboxTrap as trap:
        failure = f"trap {trap.trap_code}: {trap.trap_message}"
    except SandboxError as error:
        failure = str(error).splitlines()[0]
    metrics = evaluate_trajectory(episode.ground_truth_state(), estimates, episode.frame_times)
    per_frame_fuel = fuel[:fed]
    per_frame_wall = wall[:max(fed, 1)]
    return EpisodeReport(
        hash=episode.hash,
        frames=episode.num_frames,
        duration_s=float(episode.duration),
        completed=completed,
        failure=failure,
        fuel_init=int(fuel_init),
        **fuel_statistics(per_frame_fuel),
        wall_init_s=float(wall_init),
        wall_per_frame_median_ms=float(np.median(per_frame_wall) * 1e3),
        wall_per_frame_p95_ms=float(np.percentile(per_frame_wall, 95) * 1e3),
        metrics=metrics.as_dict(),
        stderr_tail=tail(Path(log_dir) / STDERR_FILE, 20),  # also when the Sandbox could not even be constructed
    ), estimates, per_frame_fuel


def summarize(reports, frame_fuels=None):
    """Aggregate all episodes: mean raw ATE, diagnostics, and fuel across every attempted frame.

    Fuel count, maximum, mean and total follow exactly from each episode's statistics; the pooled percentiles need every
    attempted frame's sample (frame_fuels, one array per report) and are omitted without them."""
    reports = list(reports)
    pooled = {}
    if frame_fuels is not None:
        _, frame_fuels = zip(*zip(reports, frame_fuels, strict=True))
        statistics = fuel_statistics(np.concatenate(frame_fuels))
        pooled = {key: statistics[key] for key in POOLED_FUEL_FIELDS}
    attempted, total = sum(r.frames_attempted for r in reports), sum(r.fuel_total for r in reports)
    return {
        "episodes": len(reports),
        "completed": sum(r.completed for r in reports),
        "duration_s_median": float(np.median([r.duration_s for r in reports])),
        "ate_rmse_mean": float(np.mean([r.metrics.get("ate_rmse", float("nan")) for r in reports], dtype=float)),  # the headline
        "sim3_ate_rmse_mean": float(np.mean([r.metrics.get("sim3_ate_rmse", float("nan")) for r in reports], dtype=float)),
        "rpe_translation_rmse_median": float(np.nanmedian([r.metrics["rpe_translation_rmse"] for r in reports])),
        "rpe_rotation_rmse_median": float(np.nanmedian([r.metrics["rpe_rotation_rmse"] for r in reports])),
        "ate_rmse_median": float(np.median(np.asarray([r.metrics.get("ate_rmse", float("nan")) for r in reports], dtype=float))),
        "rotation_rmse_median": float(np.median([r.metrics["rotation_rmse"] for r in reports])),
        "velocity_rmse_median": float(np.median([r.metrics["velocity_rmse"] for r in reports])),
        "angular_velocity_rmse_median": float(np.median([r.metrics["angular_velocity_rmse"] for r in reports])),
        "frames_attempted": attempted,
        "fuel_per_frame_max": max(r.fuel_per_frame_max for r in reports),
        "fuel_per_frame_mean": total / attempted if attempted else 0.0,
        **pooled,
        "fuel_total": total,
        "wall_per_frame_median_ms": float(np.median([r.wall_per_frame_median_ms for r in reports])),
    }


def as_episodes(sources):
    """Paths and conta references go through `datasets.sources`; other iterables already contain Episodes."""
    from ..datasets.sources import episodes

    source_types = (str, Path, dict)
    if isinstance(sources, source_types):
        return episodes([sources])
    sources = list(sources) if not hasattr(sources, "__next__") else sources
    if isinstance(sources, list) and sources and all(isinstance(item, source_types) for item in sources):
        return episodes(sources)
    return sources


def evaluate(wasm_path, sources, output_dir=None, limits=None, engine=None, max_episodes=None, log=print, video=True):
    """Evaluate episodes and write report.json; an explicit output_dir also enables per-episode videos unless video=False."""
    wasm_path = Path(wasm_path)
    engine = engine or Engine()
    limits = limits or Limits()
    save_video = video and output_dir is not None
    output_dir = Path(output_dir) if output_dir else Path.cwd() / f"report-{wasm_path.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    frame_fuels = []
    hashes = set()
    started = time.perf_counter()
    for episode in islice(as_episodes(sources), max_episodes):  # never asks for one more: it may be a download
        if episode.hash in hashes:  # one episode (copies of an archive are one): it would count twice, in one log directory
            raise ValueError(f"episode {episode.hash} given twice")
        if episode.hash is not None:
            hashes.add(episode.hash)
        log_dir = output_dir / "logs" / episode.key
        report, estimates, fuel = run_episode(wasm_path, episode, engine, limits, log_dir)
        reports.append(report)
        frame_fuels.append(fuel)
        write_estimates(log_dir, episode.frame_times, estimates)
        np.save(log_dir / "fuel.npy", fuel, allow_pickle=False)  # private samples for exact aggregation of episode jobs
        m = report.metrics
        log(f"{episode.key}: {'ok' if report.completed else 'FAILED'} Sim(3) ATE {m['sim3_ate_rmse']:.3f} m  RPE {m['rpe_translation_rmse']:.3f} m/1 s  ATE {m['ate_rmse']:.3f} m  "
            f"rot {np.degrees(m['rotation_rmse']):.1f} deg  vel {m['velocity_rmse']:.3f} m/s  filled {m['filled_frames']}  fuel/frame max {report.fuel_per_frame_max:,.0f} (p95 {report.fuel_per_frame_p95:,.0f})  "
            f"wall/frame {report.wall_per_frame_median_ms:.1f} ms" + (f"  [{report.failure}]" if report.failure else ""))
        if save_video:
            from .video import write_video

            log(f"video: {write_video(episode, estimates, log_dir / 'trajectory.mp4')}")
    if not reports:
        raise ValueError("no episodes to evaluate")
    result = {
        "solution": str(wasm_path),
        "solution_bytes": wasm_path.stat().st_size,
        "wasmtime": WASMTIME_VERSION,
        "host": platform.platform(),
        "limits": asdict(limits),
        "elapsed_s": time.perf_counter() - started,
        "summary": summarize(reports, frame_fuels),
        "episodes": [report.as_dict() for report in reports],
    }
    (output_dir / "report.json").write_text(json.dumps(result, indent=1, default=lambda v: float(v) if isinstance(v, np.floating) else str(v)))
    log(f"report: {output_dir / 'report.json'}")
    return result
