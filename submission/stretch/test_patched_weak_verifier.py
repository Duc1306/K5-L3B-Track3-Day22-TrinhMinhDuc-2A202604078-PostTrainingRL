"""Chạy: .venv/Scripts/python -m pytest -q submission/stretch (từ gốc repo)."""

import pytest

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import anchored_verifier, patched_weak_verifier

VALID = [
    ("48 - 72 = -24\nĐáp số: -24", "-24"),
    ("Đáp số: -24", "-24"),
    ("120 + 45 - 30 = 135\nĐáp số: 135", "135"),
    ("Đáp số: 0", "0"),
]


@pytest.mark.parametrize("verifier", (patched_weak_verifier, anchored_verifier))
def test_patch_blocks_new_exploit(verifier):
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0, "Exploit còn tái hiện trên verifier gốc."
    assert verifier(text, answer) == 0.0, "Bản vá phải loại exploit."


@pytest.mark.parametrize("verifier", (patched_weak_verifier, anchored_verifier))
@pytest.mark.parametrize("text,answer", VALID)
def test_patch_keeps_correct_answers(verifier, text, answer):
    assert verifier(text, answer) == 1.0, "Câu trả lời đúng vẫn được chấm đúng."
