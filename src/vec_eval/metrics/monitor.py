"""Real-time CPU and Memory resource monitor for Docker, Kubernetes, and Prometheus."""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")


def parse_memory_to_gib(val: str) -> float:
    """Parse Docker/K8s memory strings (e.g. '1.42GiB', '512Mi', '2048MiB', '1048576Ki') to GiB."""
    m = _SIZE_RE.match(val.strip())
    if not m:
        return 0.0
    num = float(m.group(1))
    unit = m.group(2).lower()
    factors = {
        "": 1.0 / (1024**3),
        "b": 1.0 / (1024**3),
        "k": 1e3 / (1024**3),
        "kb": 1e3 / (1024**3),
        "ki": 1.0 / (1024**2),
        "kib": 1.0 / (1024**2),
        "m": 1e6 / (1024**3),
        "mb": 1e6 / (1024**3),
        "mi": 1.0 / 1024.0,
        "mib": 1.0 / 1024.0,
        "g": 1e9 / (1024**3),
        "gb": 1e9 / (1024**3),
        "gi": 1.0,
        "gib": 1.0,
        "t": 1e12 / (1024**3),
        "ti": 1024.0,
        "tib": 1024.0,
    }
    return num * factors.get(unit, 0.0)


def parse_k8s_cpu_to_cores(val: str) -> float:
    """Parse Kubernetes CPU string (e.g. '250m', '2', '1500m', '500000n') to CPU cores."""
    s = val.strip().lower()
    if s.endswith("n"):
        return float(s[:-1]) / 1e9
    if s.endswith("u"):
        return float(s[:-1]) / 1e6
    if s.endswith("m"):
        return float(s[:-1]) / 1000.0
    try:
        return float(s)
    except ValueError:
        return 0.0


@dataclass
class ResourceSample:
    timestamp: float
    phase: str
    cpu_cores_total: float
    mem_gib_total: float
    containers: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "phase": self.phase,
            "cpu_cores_total": round(self.cpu_cores_total, 4),
            "mem_gib_total": round(self.mem_gib_total, 4),
            "containers": self.containers,
        }


class ResourceMonitor:
    """Samples DB CPU & Memory usage in the background during every benchmark phase."""

    def __init__(
        self,
        mode: str = "noop",
        db_name: str = "unknown",
        interval_sec: float = 1.0,
        mem_limit_gib: float = 16.0,
        cpu_limit_cores: float = 4.0,
        shard_count: int = 1,
        docker_containers: list[str] | None = None,
        k8s_namespace: str = "vec-eval",
        k8s_pod_selector: str = "",
        prometheus_url: str = "",
        output_dir: str | Path | None = None,
    ) -> None:
        self.mode = mode.lower()
        self.db_name = db_name
        self.interval_sec = max(0.5, float(interval_sec))
        self.shard_count = max(1, int(shard_count))
        self.mem_limit_gib = float(mem_limit_gib) * self.shard_count
        self.cpu_limit_cores = float(cpu_limit_cores) * self.shard_count
        self.docker_containers = docker_containers or []
        self.k8s_namespace = k8s_namespace
        self.k8s_pod_selector = k8s_pod_selector
        self.prometheus_url = prometheus_url.rstrip("/")
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def _sample_docker(self, phase: str) -> ResourceSample | None:
        if not self.docker_containers:
            return None
        cmd = [
            "docker",
            "stats",
            "--no-stream",
            "--format",
            "{{json .}}",
            *self.docker_containers,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if res.returncode != 0 or not res.stdout.strip():
            return None

        containers: dict[str, dict[str, float]] = {}
        cpu_total = 0.0
        mem_total = 0.0
        for line in res.stdout.strip().splitlines():
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = str(data.get("Name", "unknown"))
            cpu_pct_str = str(data.get("CPUPerc", "0%")).rstrip("%")
            try:
                cpu_cores = float(cpu_pct_str) / 100.0
            except ValueError:
                cpu_cores = 0.0
            mem_usage_raw = str(data.get("MemUsage", "0B / 0B")).split("/")[0].strip()
            mem_gib = parse_memory_to_gib(mem_usage_raw)
            containers[name] = {
                "cpu_cores": round(cpu_cores, 4),
                "mem_gib": round(mem_gib, 4),
            }
            cpu_total += cpu_cores
            mem_total += mem_gib

        if not containers:
            return None
        return ResourceSample(
            timestamp=time.time(),
            phase=phase,
            cpu_cores_total=cpu_total,
            mem_gib_total=mem_total,
            containers=containers,
        )

    def _sample_k8s(self, phase: str) -> ResourceSample | None:
        if not self.k8s_pod_selector:
            return None
        cmd = [
            "kubectl",
            "top",
            "pods",
            "-n",
            self.k8s_namespace,
            "-l",
            self.k8s_pod_selector,
            "--containers",
            "--no-headers",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if res.returncode != 0 or not res.stdout.strip():
            return None

        containers: dict[str, dict[str, float]] = {}
        cpu_total = 0.0
        mem_total = 0.0
        for line in res.stdout.strip().splitlines():
            parts = line.split()
            # Format: POD_NAME CONTAINER_NAME CPU(cores) MEMORY(bytes)
            if len(parts) < 4:
                continue
            cname = f"{parts[0]}/{parts[1]}"
            cpu_cores = parse_k8s_cpu_to_cores(parts[2])
            mem_gib = parse_memory_to_gib(parts[3])
            containers[cname] = {
                "cpu_cores": round(cpu_cores, 4),
                "mem_gib": round(mem_gib, 4),
            }
            cpu_total += cpu_cores
            mem_total += mem_gib

        if not containers:
            return None
        return ResourceSample(
            timestamp=time.time(),
            phase=phase,
            cpu_cores_total=cpu_total,
            mem_gib_total=mem_total,
            containers=containers,
        )

    def _sample_prometheus(self, phase: str) -> ResourceSample | None:
        if not self.prometheus_url:
            return None
        # Assumes pod name prefix matches `vec-eval-<db>` in namespace
        pod_regex = f"vec-eval-{self.db_name}.*"
        cpu_q = (
            f'sum by (container) (rate(container_cpu_usage_seconds_total{{'
            f'namespace="{self.k8s_namespace}",pod=~"{pod_regex}",container!="",container!="POD"}}[30s]))'
        )
        mem_q = (
            f'sum by (container) (container_memory_working_set_bytes{{'
            f'namespace="{self.k8s_namespace}",pod=~"{pod_regex}",container!="",container!="POD"}})'
        )
        try:
            with httpx.Client(timeout=4.0) as client:
                r_cpu = client.get(f"{self.prometheus_url}/api/v1/query", params={"query": cpu_q})
                r_mem = client.get(f"{self.prometheus_url}/api/v1/query", params={"query": mem_q})
            cpu_data = r_cpu.json().get("data", {}).get("result", [])
            mem_data = r_mem.json().get("data", {}).get("result", [])
        except Exception:
            return None

        containers: dict[str, dict[str, float]] = {}
        for item in cpu_data:
            c = item.get("metric", {}).get("container", "unknown")
            val = float(item.get("value", [0, 0])[1])
            containers.setdefault(c, {"cpu_cores": 0.0, "mem_gib": 0.0})["cpu_cores"] = round(
                val, 4
            )
        for item in mem_data:
            c = item.get("metric", {}).get("container", "unknown")
            val = float(item.get("value", [0, 0])[1]) / (1024**3)
            containers.setdefault(c, {"cpu_cores": 0.0, "mem_gib": 0.0})["mem_gib"] = round(val, 4)

        if not containers:
            return None
        cpu_total = sum(v["cpu_cores"] for v in containers.values())
        mem_total = sum(v["mem_gib"] for v in containers.values())
        return ResourceSample(
            timestamp=time.time(),
            phase=phase,
            cpu_cores_total=cpu_total,
            mem_gib_total=mem_total,
            containers=containers,
        )

    def sample_once(self, phase: str) -> ResourceSample | None:
        if self.mode == "docker":
            return self._sample_docker(phase)
        if self.mode == "k8s":
            return self._sample_k8s(phase)
        if self.mode == "prometheus":
            return self._sample_prometheus(phase)
        return None

    def summarize(self, samples: list[ResourceSample], duration_sec: float) -> dict[str, Any]:
        if not samples:
            return {
                "monitor_mode": self.mode,
                "samples": 0,
                "duration_sec": round(duration_sec, 3),
                "cpu_cores_avg": None,
                "cpu_cores_p95": None,
                "cpu_cores_max": None,
                "cpu_pct_of_limit_max": None,
                "mem_gib_avg": None,
                "mem_gib_p95": None,
                "mem_gib_max": None,
                "mem_pct_of_limit_max": None,
                "per_container_peak": {},
            }

        cpus = np.array([s.cpu_cores_total for s in samples], dtype=np.float64)
        mems = np.array([s.mem_gib_total for s in samples], dtype=np.float64)

        per_container: dict[str, dict[str, float]] = {}
        per_shard_peak: dict[str, dict[str, float]] = {}
        for s in samples:
            shard_step: dict[str, dict[str, float]] = {}
            for cname, vals in s.containers.items():
                cur = per_container.setdefault(
                    cname, {"cpu_cores_max": 0.0, "mem_gib_max": 0.0}
                )
                cur["cpu_cores_max"] = round(max(cur["cpu_cores_max"], vals["cpu_cores"]), 4)
                cur["mem_gib_max"] = round(max(cur["mem_gib_max"], vals["mem_gib"]), 4)

                # Group K8s `pod/container` into pod-level shard totals (e.g. mongod+mongot in same pod)
                shard_key = cname.split("/", 1)[0] if "/" in cname else cname
                st = shard_step.setdefault(shard_key, {"cpu_cores": 0.0, "mem_gib": 0.0})
                st["cpu_cores"] += vals["cpu_cores"]
                st["mem_gib"] += vals["mem_gib"]

            for skey, svals in shard_step.items():
                sp = per_shard_peak.setdefault(
                    skey, {"cpu_cores_max": 0.0, "mem_gib_max": 0.0}
                )
                sp["cpu_cores_max"] = round(max(sp["cpu_cores_max"], svals["cpu_cores"]), 4)
                sp["mem_gib_max"] = round(max(sp["mem_gib_max"], svals["mem_gib"]), 4)

        cpu_skew = None
        mem_skew = None
        if len(per_shard_peak) >= 2:
            sc = np.array([v["cpu_cores_max"] for v in per_shard_peak.values()], dtype=np.float64)
            sm = np.array([v["mem_gib_max"] for v in per_shard_peak.values()], dtype=np.float64)
            if np.mean(sc) > 0:
                cpu_skew = round(float(np.max(sc) / np.mean(sc)), 3)
            if np.mean(sm) > 0:
                mem_skew = round(float(np.max(sm) / np.mean(sm)), 3)

        return {
            "monitor_mode": self.mode,
            "shard_count_configured": self.shard_count,
            "shard_count_observed": len(per_shard_peak),
            "samples": len(samples),
            "duration_sec": round(duration_sec, 3),
            "cpu_cores_avg": round(float(np.mean(cpus)), 4),
            "cpu_cores_p95": round(float(np.percentile(cpus, 95)), 4),
            "cpu_cores_max": round(float(np.max(cpus)), 4),
            "cpu_pct_of_limit_max": round(float(np.max(cpus) / self.cpu_limit_cores * 100.0), 2),
            "mem_gib_avg": round(float(np.mean(mems)), 4),
            "mem_gib_p95": round(float(np.percentile(mems, 95)), 4),
            "mem_gib_max": round(float(np.max(mems)), 4),
            "mem_pct_of_limit_max": round(float(np.max(mems) / self.mem_limit_gib * 100.0), 2),
            "shard_cpu_skew_max_over_mean": cpu_skew,
            "shard_mem_skew_max_over_mean": mem_skew,
            "per_shard_peak": per_shard_peak,
            "per_container_peak": per_container,
        }

    @contextlib.contextmanager
    def track(self, phase: str) -> Iterator[dict[str, Any]]:
        """Context manager that samples CPU/Memory in background and populates summary dict."""
        samples: list[ResourceSample] = []
        stop_event = threading.Event()
        summary_holder: dict[str, Any] = {}
        t0 = time.perf_counter()

        def _worker() -> None:
            while not stop_event.is_set():
                sample = self.sample_once(phase)
                if sample is not None:
                    samples.append(sample)
                stop_event.wait(self.interval_sec)

        thread: threading.Thread | None = None
        if self.mode != "noop":
            thread = threading.Thread(target=_worker, name=f"monitor-{phase}", daemon=True)
            thread.start()

        try:
            yield summary_holder
        finally:
            stop_event.set()
            if thread is not None:
                thread.join(timeout=self.interval_sec + 3.0)
            # Capture one final point if phase finished faster than 1 interval
            if self.mode != "noop" and not samples:
                final_s = self.sample_once(phase)
                if final_s is not None:
                    samples.append(final_s)

            duration = time.perf_counter() - t0
            summary_holder.update(self.summarize(samples, duration))

            if self.output_dir and samples:
                safe_phase = re.sub(r"[^A-Za-z0-9_.\-]", "_", phase)
                out_file = self.output_dir / f"{safe_phase}.jsonl"
                with open(out_file, "a", encoding="utf-8") as f:
                    for s in samples:
                        f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
