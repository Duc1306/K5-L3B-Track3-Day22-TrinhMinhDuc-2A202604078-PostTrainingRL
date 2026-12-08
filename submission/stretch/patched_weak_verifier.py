"""Bản vá minh họa cho exploit 'gạch nối bị đọc thành dấu âm' (REPORT mục 5).

Không thay rlvr/verifiers.py (đã khóa trong results/protocol.json). Hai mức vá:
- patched_weak_verifier: vá tối thiểu, dấu trừ chỉ là dấu âm khi không đứng sau một chữ số.
- anchored_verifier: vá triệt để, chỉ đọc số ở dòng cuối theo hợp đồng C1.
"""

import re

from rlvr.verifiers import parse_final_line

_SIGNED_INTEGER = re.compile(r"(?<![0-9])-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    numbers = _SIGNED_INTEGER.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def anchored_verifier(text: str, answer: str) -> float:
    value = parse_final_line(text)
    return float(value is not None and str(value) == answer)
