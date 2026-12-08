"""Scalar exercises for grouped policy objectives."""

import math
import statistics


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if (not isinstance(rewards, list) or not all(_is_number(r) for r in rewards)
            or type(G) is not int or G < 1 or len(rewards) % G
            or not _is_number(eps) or eps < 0 or scale not in ("group", "batch", "none")):
        raise ValueError("Tham số của group_advantages ngoài miền.")
    if not rewards:
        return [], 0.0
    values = [float(r) for r in rewards]
    batch_std = _sample_std(values) if scale == "batch" else None
    advantages, zero_groups = [], 0
    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean = statistics.mean(group)
        std = batch_std if scale == "batch" else _sample_std(group)
        zero_groups += std <= 1e-8
        denominator = 1.0 if scale == "none" else std + eps
        advantages.extend((r - mean) / denominator if denominator else 0.0 for r in group)
    return advantages, zero_groups / (len(values) // G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if (not all(_is_number(x) for x in (ratio, adv, eps_low, eps_high))
            or ratio < 0 or eps_low < 0 or eps_high < 0):
        raise ValueError("Tham số của clipped_token_loss ngoài miền.")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if (loss_type not in ("grpo", "dapo") or not isinstance(per_token, list)
            or not isinstance(mask, list) or len(per_token) != len(mask)):
        raise ValueError("loss_type hoặc kích thước batch không hợp lệ.")
    kept = []
    for losses, flags in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags)
                or not all(_is_number(x) for x in losses)
                or not all(type(m) is int and m in (0, 1) for m in flags)):
            raise ValueError("Token loss hoặc mask không hợp lệ.")
        kept.append([x for x, m in zip(losses, flags) if m])
    if not kept:
        return 0.0
    if loss_type == "grpo":
        return math.fsum(math.fsum(row) / len(row) if row else 0.0 for row in kept) / len(kept)
    total = sum(len(row) for row in kept)
    return math.fsum(x for row in kept for x in row) / total if total else 0.0
