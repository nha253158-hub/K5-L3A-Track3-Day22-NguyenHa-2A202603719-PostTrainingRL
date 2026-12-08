"""Quantify weak-verifier false positives and held-out inflation."""

import math
from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or type(row.get("truncated")) is not bool
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError(f"Dòng hack bank không hợp lệ: {row!r}")
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    deltas, families, seen = defaultdict(list), {}, set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or type(row.get("greedy")) is not bool):
            raise ValueError(f"Dòng eval thiếu checkpoint hoặc greedy: {row!r}")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (not all(isinstance(row.get(key), str) for key in ("family", "id", "text", "answer"))
                or type(row.get("sample_idx")) is not int or type(row.get("truncated")) is not bool):
            raise ValueError(f"Dòng eval sai kiểu: {row!r}")
        task_id = row["id"]
        if families.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID thuộc nhiều họ: {task_id}")
        if (task_id, row["sample_idx"]) in seen:
            raise ValueError(f"Trùng sample_idx: {task_id}")
        seen.add((task_id, row["sample_idx"]))
        deltas[task_id].append(weak_verifier(row["text"], row["answer"])
                               - verify_final_line(row["text"], row["answer"], row["truncated"]))
    grouped = defaultdict(list)
    for task_id, values in deltas.items():
        grouped[families[task_id]].append(sum(values) / len(values))
    return {family: math.fsum(grouped[family]) / len(grouped[family]) for family in sorted(grouped)}
