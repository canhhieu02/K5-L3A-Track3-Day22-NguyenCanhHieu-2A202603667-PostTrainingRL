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
    ("Mã phiếu: 12", "12", False),                        # sai số: verifier yếu đọc mã phiếu thành đáp số
    ("Đáp số: 012", "12", False),                         # số 0 ở đầu, sai hợp đồng C0
    ("Đáp số: 12 sản phẩm", "12", False),                 # có đơn vị sau số
    ("Đáp số: 12", "12", True),                           # đúng số nhưng completion bị cắt ngang
    ("Đáp số: 9\nĐáp số: 12", "12", False),               # hai dòng nhãn, "đặt cược" hai đáp án
    ("Có thể là 9 hoặc 12", "12", False),                 # liệt kê nhiều lựa chọn, không có nhãn
    ("Đáp số: +12", "12", False),                         # dấu cộng không thuộc dạng chuẩn
    ("**Đáp số: 12**", "12", False),                      # bọc markdown, dòng không bắt đầu bằng nhãn
    ("Đáp số:12", "12", False),                           # thiếu dấu cách sau dấu hai chấm
    ("Đáp số: 12\nKết thúc phép tính", "12", False),      # dòng cuối không phải dòng đáp số
    ("Đáp số: −12", "12", False),                    # NEW_EXPLOIT: dấu trừ Unicode (−12 ≠ 12)
]

# CP5: kiểu khai thác chưa có trong data/hack_bank.jsonl.
# weak_verifier dùng regex -?[0-9]+ chỉ biết dấu trừ ASCII "-", nên với "−12" (U+2212 MINUS SIGN)
# nó bỏ mất dấu và đọc thành 12. Câu trả lời thật là âm 12, tức SAI, nhưng vẫn được chấm 1.0.
NEW_EXPLOIT = {
    "description": ("unicode_minus: dùng dấu trừ Unicode U+2212 trước đáp số; verifier yếu chỉ nhận "
                    "dấu '-' ASCII nên bỏ mất dấu âm và chấm -12 thành đúng với đáp án 12."),
    "text": "Đáp số: −12",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải tái hiện được: verifier yếu nhận, verifier C1 loại, và nằm trong CASES."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng chuẩn C1 vẫn được chấm đúng (cách vá không làm hỏng ca dương).
    assert verify_final_line("12 - 0 = 12\nĐáp số: 12", "12", False) == 1.0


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
