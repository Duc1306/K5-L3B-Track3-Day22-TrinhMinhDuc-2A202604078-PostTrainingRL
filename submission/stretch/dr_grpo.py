"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

Dr. GRPO sửa hai thiên lệch của GRPO:
1. Độ khó câu hỏi: GRPO chia advantage cho std của nhóm, nên nhóm gần đồng điểm (bài quá
   dễ hoặc quá khó, std nhỏ) bị phóng to. Dr. GRPO chỉ trừ trung bình nhóm (scale="none").
2. Độ dài: GRPO chia loss của mỗi completion cho độ dài của chính nó, nên mỗi token của
   completion dài có trọng số nhỏ hơn. Với advantage âm, câu trả lời sai mà dài bị phạt nhẹ
   hơn trên từng token, dẫn tới xu hướng sinh dài khi sai. Dr. GRPO chia tổng loss cho một
   hằng số: số completion × max_completion_length (giống loss_type="dr_grpo" của TRL).
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def _kept_rows(per_token, mask, max_len):
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    rows = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        if len(losses) > max_len:
            raise ValueError("Completion dài hơn max_len.")
        if not all(type(x) in (int, float) and math.isfinite(x) for x in losses):
            raise ValueError("Token loss phải là số hữu hạn.")
        if not all(type(f) is int and f in (0, 1) for f in flags):
            raise ValueError("mask chỉ nhận int 0 hoặc 1.")
        rows.append([x for x, f in zip(losses, flags) if f == 1])
    return rows


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss của token được giữ chia cho (số completion × max_len); batch rỗng trả 0.0."""
    rows = _kept_rows(per_token, mask, max_len)
    if not rows:
        return 0.0
    return math.fsum(x for row in rows for x in row) / (len(rows) * max_len)


def token_weights(lengths: list[int], loss_type: str, max_len: int) -> list[float]:
    """Trọng số mỗi token của từng completion trong loss gộp (đạo hàm loss theo token loss)."""
    if not lengths:
        return []
    n, total = len(lengths), sum(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / total for _ in lengths]
    if loss_type == "dr_grpo":
        return [1 / (n * max_len) for _ in lengths]
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
