"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_WS = " \t\n\r\f\v"
_SPLIT_RANK = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokenize(expr: str) -> list[tuple[str, str, bool]]:
    """Tách chuỗi thành token (kind, value, glued).

    kind là "num" hoặc "op"; glued=True với dấu '-' đứng liền trước chữ số
    (chỉ dấu như vậy mới được hiểu là dấu âm một ngôi). Bỏ khoảng trắng.
    """
    tokens: list[tuple[str, str, bool]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _WS:
            i += 1
            continue
        if "0" <= ch <= "9":
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("num", expr[i:j], False))
            i = j
            continue
        if ch in "+-*()":
            glued = ch == "-" and i + 1 < n and "0" <= expr[i + 1] <= "9"
            tokens.append(("op", ch, glued))
            i += 1
            continue
        raise ValueError(f"Ký tự ngoài miền: {ch!r}")
    return tokens


class _Parser:
    """Parser đệ quy: expr := term (('+'|'-') term)* ; term := factor ('*' factor)*."""

    def __init__(self, expr: str):
        self.tokens = _tokenize(expr)
        self.pos = 0

    def peek_op(self):
        if self.pos < len(self.tokens) and self.tokens[self.pos][0] == "op":
            return self.tokens[self.pos][1]
        return None

    def take(self):
        if self.pos >= len(self.tokens):
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        return self.tokens[self.pos - 1]

    def parse(self):
        tree = self.expr_()
        if self.pos != len(self.tokens):
            raise ValueError("Thừa token sau biểu thức.")
        return tree

    def expr_(self):
        tree = self.term()
        while self.peek_op() in ("+", "-"):
            op = self.take()[1]
            tree = (op, tree, self.term())  # kết hợp trái
        return tree

    def term(self):
        tree = self.factor()
        while self.peek_op() == "*":
            self.take()
            tree = ("*", tree, self.factor())
        return tree

    def factor(self):
        kind, value, glued = self.take()
        if kind == "num":
            return int(value)
        if value == "(":
            tree = self.expr_()
            if self.peek_op() != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            self.take()
            return tree
        if value == "-" and glued:
            # Dấu âm một ngôi chỉ hợp lệ khi đứng LIỀN trước literal.
            return -int(self.take()[1])
        raise ValueError(f"Token không hợp lệ ở vị trí này: {value!r}")


def _canonical(tree) -> str:
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    a, b = _canonical(left), _canonical(right)
    if op in "+*" and b < a:
        a, b = b, a
    return f"({a}{op}{b})"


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
        raise TypeError("expr phải là str")
    return _canonical(_Parser(expr).parse())


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
        raise ValueError("prompt phải là list message (dict).")
    if row.get("split") not in _SPLIT_RANK:
        raise ValueError("split phải thuộc train_pool, dev, heldout.")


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    heldout = set(heldout_families)
    prepared = []
    for row in rows:
        _check_row(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout.")
        fingerprint = expr_fingerprint(row["expr"])  # ValueError nếu expr sai
        canon = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((row["id"], _SPLIT_RANK[target], canon), target, fingerprint, row))

    prepared.sort(key=lambda item: item[0])
    out: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for _, target, fingerprint, row in prepared:
        phash = prompt_hash(row["prompt"])
        if row["id"] in seen_ids or phash in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(phash)
        seen_fps.add(fingerprint)
        out[target].append(row)  # giữ nguyên dict gốc, không sửa
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_index(passrates) -> dict[str, dict]:
    """Kiểm tra từng dòng passrate và trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    index: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8].")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n phải bằng 8.")
        if row["id"] in index:
            raise ValueError(f"ID trùng: {row['id']}")
        index[row["id"]] = row
    return index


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
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    index = _passrate_index(passrates)
    eligible = sorted((row for row in index.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:  # giữ thứ tự (abs(c-4), id) trong từng họ
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    cursor = {family: 0 for family in families}
    picked: list[str] = []
    while len(picked) < n:
        for family in families:
            if cursor[family] < len(queues[family]):
                picked.append(queues[family][cursor[family]])
                cursor[family] += 1
                if len(picked) == n:
                    break
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    index = _passrate_index(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    if not ids:
        return 0.0
    total = 0.0
    for task_id in ids:
        if task_id not in index:
            raise ValueError(f"Thiếu ID: {task_id}")
        total += zero_std_prob(index[task_id]["c"] / 8, G)
    return total / len(ids)
