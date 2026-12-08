"""S3 · Verifier cho đầu ra JSON dạng {"net_quantity": <int>}.

Hợp đồng (chặt như C1, nhưng cho đầu ra có cấu trúc):
- Cả completion (sau khi bỏ whitespace hai đầu) là đúng một JSON object.
- Object có đúng một khóa "net_quantity"; khóa trùng ở bất kỳ mức lồng nào bị loại.
- Giá trị là số nguyên JSON thật: không nhận true/false (bool là lớp con của int trong
  Python), số thực (135.0), chuỗi ("135"), NaN hay Infinity.
- Completion bị cắt (truncated=True) luôn nhận 0.
"""

import json
import re

KEY = "net_quantity"
_CANONICAL_INTEGER = re.compile(r"0|-?[1-9][0-9]*")


class _Rejected(ValueError):
    pass


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Rejected("Khóa trùng trong JSON object.")
    return dict(pairs)


def _reject_constant(name):
    raise _Rejected(f"Không nhận hằng {name}.")


def parse_net_quantity(text) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys,
                           parse_constant=_reject_constant)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {KEY}:
        return None
    quantity = value[KEY]
    return quantity if type(quantity) is int else None


def verify_json(text, answer, truncated: bool = False) -> float:
    """Trả 1.0 khi JSON hợp lệ, net_quantity khớp answer (str nguyên chuẩn) và không bị cắt."""
    if type(truncated) is not bool or truncated:
        return 0.0
    if not isinstance(answer, str) or _CANONICAL_INTEGER.fullmatch(answer) is None:
        return 0.0
    quantity = parse_net_quantity(text)
    return 1.0 if quantity is not None and str(quantity) == answer else 0.0
