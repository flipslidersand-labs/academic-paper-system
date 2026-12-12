"""ci.yml のスモークテストがホストの全 IF に公開しないことの検査 (#1036)。

スモークテストの API_KEY は公開リポに書かれた固定値なので、`-p 8020:8020` (0.0.0.0 へ公開) にすると、
self-hosted runner へ切り替えたときに同じ網の他ホストから叩ける。ループバックにだけ束縛する。
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"

_PUBLISH = re.compile(r"(?:^|\s)(?:-p|--publish)(?:\s+|=)(\S+)")


def _smoke_run_script() -> str:
    jobs = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]
    scripts = [
        str(step["run"])
        for step in jobs["docker-build"]["steps"]
        if "docker run" in str(step.get("run", "")) and "--name smoke" in str(step["run"])
    ]
    assert len(scripts) == 1, "スモークテストの docker run を持つ step が 1 つではない (テストが空振り)"
    return scripts[0]


def test_publish_detector():
    assert _PUBLISH.findall("docker run -d -p 8020:8020 x") == ["8020:8020"]
    assert _PUBLISH.findall("docker run --publish 127.0.0.1:8020:8020 x") == ["127.0.0.1:8020:8020"]
    assert _PUBLISH.findall("docker run --publish=8020:8020 x") == ["8020:8020"]
    assert _PUBLISH.findall("docker run -d --name smoke x") == []


def test_smoke_test_publishes_on_loopback_only():
    published = _PUBLISH.findall(_smoke_run_script())
    assert published, "スモークテストの docker run に -p / --publish が無い"
    for spec in published:
        assert spec.startswith("127.0.0.1:"), f"スモークテストのポートがループバックに束縛されていない: {spec}"


def test_smoke_test_health_check_uses_loopback_address():
    # 127.0.0.1 にだけ束縛すると、localhost が ::1 に解決される環境で IPv6 側が拒否される場合がある。
    # curl の宛先も 127.0.0.1 に揃える。
    script = _smoke_run_script()
    assert "http://127.0.0.1:8020/health" in script
    assert "http://localhost:8020" not in script
