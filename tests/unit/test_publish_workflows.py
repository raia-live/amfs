"""A publish that fails must fail the run.

From May to November 2026 the npm token in this repository was dead. Every
``npm publish`` answered 404, the step ended in an echo of "Skipping", the
run stayed green, and ``@senselab-ai/amfs`` stayed on 0.3.2 while main went
to 0.4.5. Nobody was told. These read the two workflows that publish and
hold them to the rule: a version that is already published is skipped, and
one that is not is published or the job fails.
"""

from __future__ import annotations

import re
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
