"""S4 · Ví dụ tính tay cho Dr. GRPO, so với GRPO và DAPO đã viết ở CP2.

Chạy: .venv/Scripts/python -m pytest -q submission/stretch (từ gốc repo).
"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss, token_weights


def test_advantage_hand_example_mixed_group():
    # Nhóm [1, 0, 0, 1]: mean 0,5. Dr. GRPO: r − 0,5 = ±0,5.
    # GRPO chia thêm std mẫu sqrt(1/3) ≈ 0,577 (+eps) → ±0,866.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo == pytest.approx([0.8659, -0.8659, -0.8659, 0.8659], abs=1e-4)


def test_advantage_hand_example_easy_question():
    # Bài dễ [1, 1, 1, 0]: mean 0,75. Dr. GRPO: [0,25; 0,25; 0,25; −0,75].
    # Std mẫu = sqrt((3·0,25² + 0,75²)/3) = sqrt(0,25) = 0,5 → GRPO nhân advantage lên 2 lần:
    # [0,5; 0,5; 0,5; −1,5] (trừ phần eps). Bài càng dễ/khó, std càng nhỏ, GRPO càng phóng to.
    assert dr_grpo_advantages([1, 1, 1, 0], 4) == [0.25, 0.25, 0.25, -0.75]
    grpo, _ = group_advantages([1, 1, 1, 0], 4)
    assert grpo == pytest.approx([0.25 / 0.5001] * 3 + [-0.75 / 0.5001])
    assert grpo[3] / dr_grpo_advantages([1, 1, 1, 0], 4)[3] == pytest.approx(2, rel=1e-3)


def test_zero_std_group_still_zero():
    assert dr_grpo_advantages([1, 1, 1, 1, 0, 1, 0, 1], 4) == [0.0, 0.0, 0.0, 0.0, -0.5, 0.5, -0.5, 0.5]


def test_loss_hand_example_against_grpo_and_dapo():
    # Ví dụ của CP2: [[-1], [1, 1, 1]], toàn mask 1, max_len = 4.
    # GRPO: mean(−1, 1) = 0. DAPO: (−1 + 3)/4 = 0,5. Dr. GRPO: (−1 + 3)/(2·4) = 0,25.
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss(tokens, mask, 4) == 0.25


def test_loss_masked_tokens_count_in_constant_denominator():
    # Token bị mask không góp loss, nhưng mẫu số vẫn là 2 · 4 = 8: (−1 + 1 + 1)/8 = 0,125.
    assert dr_grpo_loss([[-1], [1, 1, 5]], [[1], [1, 1, 0]], 4) == 0.125
    assert dr_grpo_loss([], [], 4) == 0.0
    assert dr_grpo_loss([[3], []], [[0], []], 4) == 0.0


def test_length_bias_token_weights():
    # Completion dài 1 và 3 token, max_len = 4. Trọng số mỗi token:
    # GRPO: 1/(2·1) = 0,5 và 1/(2·3) ≈ 0,167 → token của câu dài nhẹ hơn 3 lần.
    # DAPO: 1/4 cho mọi token. Dr. GRPO: 1/(2·4) = 0,125 cho mọi token.
    assert token_weights([1, 3], "grpo", 4) == pytest.approx([0.5, 1 / 6])
    assert token_weights([1, 3], "dapo", 4) == [0.25, 0.25]
    assert token_weights([1, 3], "dr_grpo", 4) == [0.125, 0.125]


@pytest.mark.parametrize("args", (
    ([[1]], [[1]], 0), ([[1]], [[1, 1]], 4), ([[1, 1, 1]], [[1, 1, 1]], 2),
    ([[1]], [[2]], 4), ([[float("nan")]], [[1]], 4), ([[1]], [[True]], 4),
))
def test_rejects_bad_input(args):
    with pytest.raises(ValueError):
        dr_grpo_loss(*args)
