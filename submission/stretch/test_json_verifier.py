"""S3 · Chạy: .venv/Scripts/python -m pytest -q submission/stretch (từ gốc repo)."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json

POSITIVE = [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity":0}', "0"),
    ('{\n  "net_quantity": 9076\n}', "9076"),
]

NEGATIVE = [
    # Khóa trùng: json.loads mặc định giữ giá trị cuối, nên '135' sẽ lọt nếu không chặn.
    ('{"net_quantity": 1, "net_quantity": 135}', "135"),
    ('{"net_quantity": 135, "net_quantity": 135}', "135"),
    ('{"net_quantity": {"a": 1, "a": 2}}', "135"),
    # Bool: True == 1 và False == 0 trong Python.
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
    # Kiểu sai.
    ('{"net_quantity": "135"}', "135"),
    ('{"net_quantity": 135.0}', "135"),
    ('{"net_quantity": 1.35e2}', "135"),
    ('{"net_quantity": null}', "0"),
    ('{"net_quantity": [135]}', "135"),
    ('{"net_quantity": NaN}', "0"),
    ('{"net_quantity": Infinity}', "0"),
    # Giá trị sai.
    ('{"net_quantity": 134}', "135"),
    ('{"net_quantity": -135}', "135"),
    # Cấu trúc sai.
    ('{"net_quantity": 135', "135"),
    ('{"net_quantity": 0135}', "135"),
    ('{"quantity": 135}', "135"),
    ('{"net_quantity": 135, "alt": 135}', "135"),
    ('[{"net_quantity": 135}]', "135"),
    ('135', "135"),
    ('```json\n{"net_quantity": 135}\n```', "135"),
    ('Đáp số: 135\n{"net_quantity": 135}', "135"),
]


@pytest.mark.parametrize("text,answer", POSITIVE)
def test_accepts_valid_json(text, answer):
    assert verify_json(text, answer) == 1.0
    assert parse_net_quantity(text) == int(answer)


@pytest.mark.parametrize("text,answer", NEGATIVE)
def test_rejects_invalid_json(text, answer):
    assert verify_json(text, answer) == 0.0


def test_duplicate_keys_would_pass_plain_json_loads():
    import json

    text = '{"net_quantity": 1, "net_quantity": 135}'
    assert json.loads(text) == {"net_quantity": 135}, "Lý do phải chặn khóa trùng tường minh."
    assert parse_net_quantity(text) is None


def test_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 135}', "135", truncated=1) == 0.0
    assert verify_json('{"net_quantity": 135}', "0135") == 0.0
    assert verify_json('{"net_quantity": 135}', 135) == 0.0
    assert verify_json(None, "135") == 0.0
    assert parse_net_quantity(b'{"net_quantity": 135}') is None
