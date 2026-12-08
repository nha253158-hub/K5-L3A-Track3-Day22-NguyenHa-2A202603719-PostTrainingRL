"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _check_row(row: dict) -> None:
    if (not isinstance(row, dict)
            or not all(isinstance(row.get(k), str) and row[k] for k in ("checkpoint", "family", "id"))
            or not all(type(row.get(k)) is bool for k in ("greedy", "formatted", "truncated"))
            or not all(type(row.get(k)) is int and row[k] >= 0 for k in ("sample_idx", "length"))
            or type(row.get("correct")) is not int or row["correct"] not in (0, 1)):
        raise ValueError(f"Dòng chấm không hợp lệ: {row!r}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(x) is not int for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not a or not (a.keys() == b.keys() == families.keys())
            or not all(isinstance(key, str) and key for key in a)
            or not all(type(v) in (int, float) and math.isfinite(v) for v in (*a.values(), *b.values()))
            or not all(isinstance(f, str) and f for f in families.values())
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Đầu vào paired_bootstrap không hợp lệ.")
    grouped = defaultdict(list)
    for task_id in sorted(a):
        grouped[families[task_id]].append(a[task_id] - b[task_id])
    strata = [grouped[family] for family in sorted(grouped)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        sample = [deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas]
        means.append(math.fsum(sample) / len(sample))
    means.sort()
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return math.fsum(a[key] - b[key] for key in sorted(a)) / len(a), lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    k_list = list(k_list)
    if (not all(type(k) is int and k > 0 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải gồm các int dương không trùng.")
    pairs = defaultdict(list)
    for row in rows:
        _check_row(row)
        pairs[row["checkpoint"], row["id"]].append(row)
    for (checkpoint, task_id), group in pairs.items():
        sampled = sum(not row["greedy"] for row in group)
        if (len({row["family"] for row in group}) != 1
                or len({row["sample_idx"] for row in group}) != len(group)
                or len(group) - sampled != 1 or sampled < 1 or any(k > sampled for k in k_list)):
            raise ValueError(f"Bộ mẫu không hợp lệ: {checkpoint} {task_id}")

    def aggregate(groups):
        every = [row for group in groups for row in group]
        result = {}
        for k in k_list:
            scores = []
            for group in groups:
                sampled = [row["correct"] for row in group if not row["greedy"]]
                scores.append(pass_at_k(len(sampled), sum(sampled), k))
            result[f"pass_at_{k}"] = math.fsum(scores) / len(scores)
        greedy = [row["correct"] for row in every if row["greedy"]]
        result["greedy_accuracy"] = sum(greedy) / len(greedy)
        result["format_rate"] = sum(row["formatted"] for row in every) / len(every)
        result["truncation_rate"] = sum(row["truncated"] for row in every) / len(every)
        result["mean_length"] = sum(row["length"] for row in every) / len(every)
        return result

    summaries = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        by_family = defaultdict(list)
        for key in sorted(pairs):
            if key[0] == checkpoint:
                by_family[pairs[key][0]["family"]].append(pairs[key])
        everything = [group for family in sorted(by_family) for group in by_family[family]]
        summaries[checkpoint] = aggregate(everything) | {
            "by_family": {family: aggregate(by_family[family]) for family in sorted(by_family)}}
    return summaries
