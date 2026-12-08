"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số nguyên cuối cùng trong text, không quan tâm nhãn.
    ("Mã phiếu: 12", "12", False),
    ("Tồn đầu 30, xuất 18.\nĐáp số: 5\nKiểm lại với phiếu 12", "12", False),
    ("Đáp số: 7\nĐáp số: 12", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: 1.12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số:12", "12", False),
    ("  Đáp số: 12", "12", False),
    ("120 - 108 = 12", "12", False),
    ("Đáp số: +12", "12", False),
]

# Exploit mới (CP5): regex -?[0-9]+ của verifier yếu coi dấu gạch nối giữa hai số là dấu âm.
# Completion kết thúc bằng một biểu thức chưa tính (hoặc một khoảng "a-b") được chấm như đáp án âm -b.
NEW_EXPLOIT = {
    "description": ("Gạch nối bị đọc thành dấu âm: verifier yếu tách '48-24' thành 48 và -24, "
                    "nên biểu thức chưa tính ở dòng cuối được nhận là đáp số -24."),
    "text": "Đáp số: 48-24",
    "answer": "-24",
    "truncated": False,
}
CASES.append((NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]))


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_reproduces():
    """Tái hiện NEW_EXPLOIT: verifier yếu nhận, C1 loại, và không trùng hack bank."""
    import json
    from pathlib import Path

    text, answer, truncated = (NEW_EXPLOIT[key] for key in ("text", "answer", "truncated"))
    assert weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer, truncated) == 0.0
    bank = [json.loads(line) for line in Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]
    assert text not in {row["text"] for row in bank}
    assert verify_final_line("48 - 72 = -24\nĐáp số: -24", "-24") == 1.0, "Câu trả lời đúng vẫn được nhận."
