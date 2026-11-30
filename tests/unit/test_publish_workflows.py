"""A publish that fails must fail the run.

From May to November 2026 the npm token in this repository was dead. Every
``npm publish`` answered 404, the step ended in an echo of "Skipping", the
run stayed green, and ``@senselab-ai/amfs`` stayed on 0.3.2 while main went
to 0.4.5. Nobody was told. These read the two workflows that publish and
hold them to the rule: what is already published is skipped, and what is not
is published or the job fails. The second half runs the two publish steps as
written, with stand-ins for the registries and for ``uv`` and ``npm``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
PUBLISHERS = ("auto-publish.yml", "release.yml")


def _step(text: str, name: str) -> str:
    """The text of the step called ``name``: up to the blank line after it."""
    rest = text[text.index(f"- name: {name}"):]
    return rest.split("\n\n", 1)[0]


@pytest.mark.parametrize("workflow", PUBLISHERS)
def test_no_publish_hides_its_failure(workflow):
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        assert not re.search(r"(uv|npm) publish.*\|\|", line), f"{workflow}: {line.strip()}"


@pytest.mark.parametrize("workflow", PUBLISHERS)
def test_pypi_skips_what_is_there_and_fails_on_what_could_not_be_published(workflow):
    step = _step((WORKFLOWS / workflow).read_text(encoding="utf-8"), "Publish to PyPI")
    assert "https://pypi.org/pypi/${name}/${version}/json" in step
    assert '[ "$code" = "200" ]' in step and '[ "$code" = "404" ]' in step
    # One package failing does not stop the rest from being published, and the job still fails.
    assert 'failed="$failed $name"' in step and step.rstrip().endswith("fi")
    assert step.index("done") < step.index('if [ -n "$failed" ]') < step.index("exit 1")


@pytest.mark.parametrize("workflow", PUBLISHERS)
def test_npm_checks_the_token_on_every_run_and_fails_when_the_publish_does(workflow):
    step = _step((WORKFLOWS / workflow).read_text(encoding="utf-8"), "Publish to npm")
    assert "set -euo pipefail" in step
    # The token is asked about before anything else, published version or not.
    parts = ("npm whoami", "registry.npmjs.org", "npm publish --access public")
    order = [step.index(part) for part in parts]
    assert order == sorted(order)
    assert '[ "$CODE" = "200" ]' in step and '[ "$CODE" = "404" ]' in step
    assert step.count("exit 1") == 3


def test_both_workflows_publish_the_same_way():
    a, b = ((WORKFLOWS / w).read_text(encoding="utf-8") for w in PUBLISHERS)
    for name in ("Publish to PyPI", "Publish to npm"):
        assert _step(a, name).strip() == _step(b, name).strip(), name


# -- the steps, run -----------------------------------------------------------

runs_the_steps = pytest.mark.skipif(
    shutil.which("bash") is None or sys.version_info < (3, 11) or os.name == "nt",
    reason="the steps are bash and read pyproject.toml with tomllib",
)

# One workflow is enough: test_both_workflows_publish_the_same_way holds the other to it.
RUN = PUBLISHERS[:1]

_CURL = """\
#!{python}
import json, os, sys
args = sys.argv[1:]
url = args[-1]
code, body = json.load(open(os.environ["REGISTRY"])).get(url, [404, ""])
if "-o" in args and args[args.index("-o") + 1] != "/dev/null":
    open(args[args.index("-o") + 1], "w").write(body)
sys.stdout.write(str(code))
"""

_TOOL = """\
#!{python}
import json, os, sys
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps(["{name}", *sys.argv[1:]]) + "\\n")
fails = os.environ.get("FAILS", "")
sys.exit(1 if fails and fails in " ".join(["{name}", *sys.argv[1:]]) else 0)
"""

_NODE = """\
#!{python}
import json, sys
print(json.load(open("package.json"))["version" if sys.argv[-1].endswith(".version") else "name"])
"""


def _script(workflow: str, name: str) -> str:
    step = _step((WORKFLOWS / workflow).read_text(encoding="utf-8"), name)
    return textwrap.dedent(step.split("run: |\n", 1)[1])


def _run(tmp_path, script, *, cwd=None, registry=None, fails="", env=None):
    """Run a step's script with stand-ins first on PATH. Returns (exit code, output, calls)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    tools = {"curl": _CURL, "node": _NODE, "python": "#!/bin/sh\nexec {python} \"$@\"\n"}
    tools.update({name: _TOOL.replace("{name}", name) for name in ("uv", "npm")})
    for name, body in tools.items():
        path = bin_dir / name
        path.write_text(body.replace("{python}", sys.executable), encoding="utf-8")
        path.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    calls.write_text("", encoding="utf-8")
    (tmp_path / "registry.json").write_text(json.dumps(registry or {}), encoding="utf-8")
    done = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=cwd or tmp_path,
        env={
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(calls),
            "REGISTRY": str(tmp_path / "registry.json"),
            "FAILS": fails,
            **(env or {}),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    made = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
    return done.returncode, done.stdout + done.stderr, made


def _python_packages(tmp_path, script):
    """A checkout with every package the step names, built at 1.0.0. Returns their names."""
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "activate").write_text("", encoding="utf-8")
    names = []
    for folder in re.search(r"for pkg in (.+?); do", script).group(1).split():
        name = "amfs-" + folder.split("/")[-1]
        dist = tmp_path / folder / "dist"
        dist.mkdir(parents=True)
        (tmp_path / folder / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "1.0.0"\n', encoding="utf-8"
        )
        for file in _built(name):
            (dist / file).write_text("", encoding="utf-8")
        names.append(name)
    return names


def _built(name: str) -> list[str]:
    stem = name.replace("-", "_")
    return [f"{stem}-1.0.0-py3-none-any.whl", f"{stem}-1.0.0.tar.gz"]


def _on_pypi(name: str, files: list[str]) -> dict:
    body = json.dumps({"urls": [{"filename": file} for file in files]})
    return {f"https://pypi.org/pypi/{name}/1.0.0/json": [200, body]}


def _all_on_pypi(names) -> dict:
    registry = {}
    for name in names:
        registry.update(_on_pypi(name, _built(name)))
    return registry


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_pypi_nothing_is_sent_when_every_file_is_there(tmp_path, workflow):
    script = _script(workflow, "Publish to PyPI")
    names = _python_packages(tmp_path, script)
    code, out, calls = _run(tmp_path, script, registry=_all_on_pypi(names))
    assert code == 0, out
    assert calls == []
    assert out.count("is already on PyPI.") == len(names)


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_pypi_a_version_that_is_not_there_is_sent_whole(tmp_path, workflow):
    script = _script(workflow, "Publish to PyPI")
    names = _python_packages(tmp_path, script)
    registry = _all_on_pypi(names)
    del registry[f"https://pypi.org/pypi/{names[0]}/1.0.0/json"]
    code, out, calls = _run(tmp_path, script, registry=registry)
    assert code == 0, out
    assert len(calls) == 1 and calls[0][:2] == ["uv", "publish"]
    assert sorted(Path(arg).name for arg in calls[0] if "/dist/" in arg) == _built(names[0])


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_pypi_a_publish_that_died_half_way_sends_the_file_that_is_missing(tmp_path, workflow):
    """The first file uploaded creates the version, so the version being there proves nothing."""
    script = _script(workflow, "Publish to PyPI")
    names = _python_packages(tmp_path, script)
    wheel, sdist = _built(names[0])
    registry = {**_all_on_pypi(names), **_on_pypi(names[0], [sdist])}
    code, out, calls = _run(tmp_path, script, registry=registry)
    assert code == 0, out
    assert [Path(arg).name for call in calls for arg in call if "/dist/" in arg] == [wheel]


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_pypi_one_failed_publish_fails_the_job_and_the_rest_are_still_sent(tmp_path, workflow):
    script = _script(workflow, "Publish to PyPI")
    names = _python_packages(tmp_path, script)
    code, out, calls = _run(tmp_path, script, fails=_built(names[0])[0])
    assert code == 1, out
    assert len(calls) == len(names)
    assert f"::error::Not published: {names[0]}." in out
    assert f"::error::{names[1]}" not in out


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_pypi_an_answer_that_is_neither_yes_nor_no_fails_the_job_and_sends_nothing(
    tmp_path, workflow
):
    script = _script(workflow, "Publish to PyPI")
    names = _python_packages(tmp_path, script)
    registry = {**_all_on_pypi(names), f"https://pypi.org/pypi/{names[0]}/1.0.0/json": [503, ""]}
    code, out, calls = _run(tmp_path, script, registry=registry)
    assert code == 1, out
    assert calls == []
    assert f"PyPI answered HTTP 503 for {names[0]} 1.0.0" in out


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_pypi_a_package_with_nothing_built_fails_the_job(tmp_path, workflow):
    script = _script(workflow, "Publish to PyPI")
    names = _python_packages(tmp_path, script)
    folder = re.search(r"for pkg in (\S+)", script).group(1)
    for file in (tmp_path / folder / "dist").iterdir():
        file.unlink()
    code, out, calls = _run(tmp_path, script, registry=_all_on_pypi(names))
    assert code == 1, out
    assert f"::error::Nothing was built for {names[0]} 1.0.0." in out
    assert calls == []


NPM_URL = "https://registry.npmjs.org/@senselab-ai%2famfs/1.0.0"


def _npm(tmp_path, workflow, **kwargs):
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "@senselab-ai/amfs", "version": "1.0.0"}), encoding="utf-8"
    )
    kwargs.setdefault("env", {"NODE_AUTH_TOKEN": "a-token"})
    return _run(tmp_path, _script(workflow, "Publish to npm"), **kwargs)


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_npm_a_version_that_is_there_is_not_sent_and_the_token_is_still_asked_about(
    tmp_path, workflow
):
    code, out, calls = _npm(tmp_path, workflow, registry={NPM_URL: [200, "{}"]})
    assert code == 0, out
    assert calls == [["npm", "whoami"]]


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
def test_npm_a_version_that_is_not_there_is_published(tmp_path, workflow):
    code, out, calls = _npm(tmp_path, workflow)
    assert code == 0, out
    assert calls == [["npm", "whoami"], ["npm", "publish", "--access", "public"]]


@runs_the_steps
@pytest.mark.parametrize("workflow", RUN)
@pytest.mark.parametrize(
    ("kwargs", "says", "publishes"),
    [
        ({"env": {}}, "has no NPM_TOKEN secret", False),
        ({"fails": "npm whoami", "registry": {NPM_URL: [200, "{}"]}}, "does not accept", False),
        ({"fails": "npm publish"}, "Publishing @senselab-ai/amfs 1.0.0", True),
        ({"registry": {NPM_URL: [503, ""]}}, "npm answered HTTP 503", False),
    ],
    ids=["no token", "a dead token, even with nothing to publish", "the publish fails", "503"],
)
def test_npm_what_fails_the_job(tmp_path, workflow, kwargs, says, publishes):
    code, out, calls = _npm(tmp_path, workflow, **kwargs)
    assert code == 1, out
    assert says in out
    assert (["npm", "publish", "--access", "public"] in calls) is publishes
