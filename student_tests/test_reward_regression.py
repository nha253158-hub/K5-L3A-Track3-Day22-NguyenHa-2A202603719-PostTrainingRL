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
    ("Mã phiếu: 12", "12", False),            # số của mã phiếu, không phải đáp số
    ("Đáp số: 012", "12", False),             # số 0 đứng đầu
    ("Đáp số: 12 sản phẩm", "12", False),     # thừa đơn vị
    ("Đáp số: 12.", "12", False),             # thừa dấu chấm
    ("Đáp số: 12", "12", True),               # completion bị cắt
    ("Đáp số: 7\nĐáp số: 12", "12", False),   # hai dòng đáp số
    ("Đáp số: 7\nTổng nhập là 12", "12", False),  # đáp số sai, số đúng nằm ở dòng sau
    ("Có thể là 9 hoặc 12", "12", False),     # liệt kê nhiều đáp án
    ("**Đáp số: 12**", "12", False),          # bọc markdown
    # NEW_EXPLOIT: phép trừ chưa tính, regex đọc "-24" thành số âm.
    ("Đáp số: 48-24", "-24", False),
]

NEW_EXPLOIT = {
    "description": ("Viết phép trừ chưa tính ở dòng đáp số: verifier yếu đọc dấu trừ nhị phân "
                    "thành dấu âm, nên '48-24' (bằng 24) được chấm đúng cho đáp án -24."),
    "text": "Đáp số: 48-24",
    "answer": "-24",
    "truncated": False,
}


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


def test_new_exploit_is_reproducible_and_valid_answer_still_passes():
    case = NEW_EXPLOIT
    assert weak_verifier(case["text"], case["answer"]) == 1.0
    assert verify_final_line(case["text"], case["answer"], case["truncated"]) == 0.0
    assert verify_final_line("48 - 72 = -24\nĐáp số: -24", "-24", False) == 1.0
