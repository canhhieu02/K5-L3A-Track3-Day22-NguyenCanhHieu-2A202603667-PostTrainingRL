"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def _require(row, field, kind) -> None:
    value = row.get(field) if isinstance(row, dict) else None
    if kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, kind)
    if not ok:
        raise ValueError(f"Trường {field} thiếu hoặc sai kiểu.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        for field, kind in (("label", bool), ("truncated", bool), ("text", str), ("answer", str)):
            _require(row, field, kind)
    negatives = [row for row in rows if not row["label"]]  # mẫu số: mọi ca SAI thật sự
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    # weak_verifier không biết gì về truncated; strict nhận cờ truncated riêng.
    weak = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict = sum(1 for r in negatives
                 if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    selected = []
    for row in rows:
        _require(row, "checkpoint", str)
        _require(row, "greedy", bool)
        if row["checkpoint"] == "dapo" and not row["greedy"]:
            for field, kind in (("family", str), ("id", str), ("text", str), ("answer", str),
                                ("sample_idx", int), ("truncated", bool)):
                _require(row, field, kind)
            selected.append(row)

    family_of: dict[str, str] = {}
    deltas: dict[str, list[float]] = {}
    seen: set[tuple[str, int]] = set()
    for row in selected:
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        key = (task_id, row["sample_idx"])
        if key in seen:
            raise ValueError(f"Lặp cặp ID và sample_idx: {key}")
        seen.add(key)
        # pass@1 trên mẫu thường = tỷ lệ mẫu đúng; delta > 0 nghĩa là verifier yếu "thổi" điểm.
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(task_id, []).append(delta)

    per_family: dict[str, list[float]] = {}
    for task_id, values in deltas.items():
        per_family.setdefault(family_of[task_id], []).append(math.fsum(values) / len(values))
    return {family: math.fsum(per_family[family]) / len(per_family[family])
            for family in sorted(per_family)}
