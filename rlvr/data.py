"""Split tasks and calibrate offline group sampling."""

import json
import math
import re
from collections import defaultdict, deque

from .prompting import prompt_hash


def _counts(passrates: list[dict]) -> dict[str, int]:
    """Kiểm từng dòng calibration và trả dict id -> c."""
    counts = {}
    for row in passrates:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("id", "family"))
                or type(row.get("c")) is not int or not 0 <= row["c"] <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))
                or row["id"] in counts):
            raise ValueError(f"Dòng calibration không hợp lệ: {row!r}")
        counts[row["id"]] = row["c"]
    return counts


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    # Token: số, toán tử, ngoặc. Dấu trừ một ngôi được nhận ở parse_factor.
    tokens = [(m.group(), m.start()) for m in re.finditer(r"[0-9]+|\S", expr)]
    pos = 0

    def peek():
        return tokens[pos][0] if pos < len(tokens) else None

    def take():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Biểu thức kết thúc sớm.")
        pos += 1
        return tokens[pos - 1]

    def is_number(token):
        return token is not None and re.fullmatch(r"[0-9]+", token) is not None

    def parse_factor():
        token, start = take()
        if is_number(token):
            return str(int(token))
        if token == "-":
            # Dấu âm phải đứng liền trước literal.
            if is_number(peek()) and tokens[pos][1] == start + 1:
                return str(-int(take()[0]))
            raise ValueError("Dấu âm phải liền trước một số.")
        if token == "(":
            node = parse_sum()
            if take()[0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        raise ValueError(f"Token không hợp lệ: {token}")

    def combine(op, left, right):
        if op in "+*":
            left, right = sorted((left, right))
        return f"({left}{op}{right})"

    def parse_product():
        node = parse_factor()
        while peek() == "*":
            take()
            node = combine("*", node, parse_factor())
        return node

    def parse_sum():
        node = parse_product()
        while peek() in ("+", "-"):
            op = take()[0]
            node = combine(op, node, parse_product())
        return node

    try:
        result = parse_sum()
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu.") from error
    if pos != len(tokens):
        raise ValueError("Thừa token sau biểu thức.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    splits = ("train_pool", "dev", "heldout")
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    checked = []
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("id", "family"))
                or not isinstance(row.get("expr"), str)
                or not isinstance(row.get("prompt"), list)
                or not all(isinstance(message, dict) for message in row["prompt"])
                or row.get("split") not in splits):
            raise ValueError(f"Dòng sai cấu trúc: {row!r}")
        target = "heldout" if row["family"] in heldout_families else row["split"]
        if row["family"] not in heldout_families and target == "heldout":
            raise ValueError(f"Họ train/dev không được mang split heldout: {row['id']}")
        try:
            order = (row["id"], priority[row["split"]],
                     json.dumps(row, ensure_ascii=False, sort_keys=True))
            digest = prompt_hash(row["prompt"])
        except TypeError as error:
            raise ValueError(f"Dòng không tuần tự hóa được: {row['id']}") from error
        checked.append((order, row, target, digest, expr_fingerprint(row["expr"])))

    result = {name: [] for name in splits}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for _, row, target, digest, fingerprint in sorted(checked, key=lambda item: item[0]):
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        result[target].append(dict(row))
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Cần 0 <= p <= 1 và G là int >= 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Tham số n, lo, hi hoặc per_family ngoài miền.")
    _counts(passrates)
    eligible = sorted((row for row in passrates if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = defaultdict(deque)
    for row in eligible:
        queues[row["family"]].append(row["id"])
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if queues[family] and len(selected) < n:
                selected.append(queues[family].popleft())
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    counts = _counts(passrates)
    if len(set(ids)) != len(ids) or any(task_id not in counts for task_id in ids):
        raise ValueError("ID yêu cầu bị lặp hoặc thiếu trong passrates.")
    zero_std_prob(0.5, G)  # kiểm miền của G cả khi ids rỗng
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(counts[task_id] / 8, G) for task_id in ids) / len(ids)
