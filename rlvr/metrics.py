"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:  # không thể rút k mẫu toàn sai -> chắc chắn có ít nhất một mẫu đúng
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
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và khác rỗng.")
    if not all(_is_name(i) for i in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_real(a[i]) and _is_real(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_is_name(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    # Bootstrap "paired": lấy cùng ID cho a và b, nên chỉ cần lấy mẫu lại delta.
    delta = {i: a[i] - b[i] for i in ids}
    strata: dict[str, list[float]] = {}
    for i in sorted(ids):  # sắp ID trước -> kết quả không phụ thuộc thứ tự dict đầu vào
        strata.setdefault(families[i], []).append(delta[i])
    groups = [strata[family] for family in sorted(strata)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for values in groups:  # phân tầng: mỗi họ m ID -> rút đúng m lần trong chính họ đó
            m = len(values)
            drawn.extend(values[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return math.fsum(delta.values()) / total, lo, hi


_BOOL_FIELDS = ("greedy", "formatted", "truncated")


def _check_summary_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("checkpoint", "family", "id"):
        if not _is_name(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    for key in _BOOL_FIELDS:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _stats(rows: list[dict], k_list) -> dict:
    """Các chỉ số của một tập dòng (một checkpoint, hoặc một họ trong checkpoint)."""
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    out = {}
    for k in k_list:
        per_id = []
        for group in by_id.values():
            sampled = [r for r in group if not r["greedy"]]
            per_id.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
        out[f"pass_at_{k}"] = _mean(per_id)  # trung bình đều theo ID
    out["greedy_accuracy"] = _mean(r["correct"] for r in rows if r["greedy"])
    out["format_rate"] = _mean(float(r["formatted"]) for r in rows)
    out["truncation_rate"] = _mean(float(r["truncated"]) for r in rows)
    out["mean_length"] = _mean(r["length"] for r in rows)
    return out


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    try:
        k_list = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int.") from error
    if not k_list or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương, không trùng.")
    for row in rows:
        _check_summary_row(row)
    if not rows:
        return {}

    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for pair, group in pairs.items():
        if len({r["family"] for r in group}) != 1:
            raise ValueError(f"{pair} thuộc nhiều họ.")
        if len({r["sample_idx"] for r in group}) != len(group):
            raise ValueError(f"{pair} trùng sample_idx.")
        sampled = sum(1 for r in group if not r["greedy"])
        if sampled < 1 or len(group) - sampled != 1:
            raise ValueError(f"{pair} cần >= 1 mẫu thường và đúng 1 greedy.")
        if max(k_list) > sampled:
            raise ValueError(f"k lớn hơn số mẫu thường của {pair}.")

    result = {}
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        subset = [r for r in rows if r["checkpoint"] == checkpoint]
        summary = _stats(subset, k_list)
        summary["by_family"] = {family: _stats([r for r in subset if r["family"] == family], k_list)
                                for family in sorted({r["family"] for r in subset})}
        result[checkpoint] = summary
    return result
