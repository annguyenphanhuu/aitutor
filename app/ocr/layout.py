"""Layout-aware question ↔ figure association.

Bài toán
--------
Một trang đề thi có nhiều câu hỏi và nhiều hình. Muốn giải đúng câu có hình,
phải gửi kèm ĐÚNG hình của câu đó cho VLM.

Cách cũ đi qua hai lần đoán:
  1. LLM đọc text OCR rồi đoán hình nằm ở TRANG nào (``figure_pages``).
  2. ``select_question_visuals`` lấy toàn bộ hình của trang đó, sắp theo loại
     và DIỆN TÍCH, rồi solver lấy phần tử đầu làm ảnh chính.

Hệ quả: mọi câu có hình trên cùng một trang đều nhận CÙNG một ảnh — ảnh to
nhất. Trang 1 đề Quảng Ninh có Câu 4 (hình 94×86) và Câu 6 (hình 106×111);
cách cũ gán hình của Câu 6 cho cả hai.

Cách làm ở đây
--------------
Bỏ cả hai lần đoán, dùng thẳng toạ độ mà PyMuPDF đã có sẵn:

    Mỗi hình thuộc về mốc "Câu N" đứng ngay trước nó theo THỨ TỰ ĐỌC.

Thứ tự đọc = (trang, cột, y); với hình, y là tâm theo chiều dọc. Nhờ xét theo thứ tự đọc trên toàn tài liệu thay
vì trong phạm vi một trang, trường hợp hình nằm ở đầu trang sau còn câu hỏi
bắt đầu từ trang trước được xử lý tự nhiên, không cần luật riêng.

Chi phí: 0 API call.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Mốc câu hỏi: "Câu 1:", "Câu 12.", "Bài 3)"
_ANCHOR_RE = re.compile(r"^\s*(C[âaÂA]u|B[àaÀA]i)\s*(\d{1,2})\s*[:.\)]?", re.UNICODE)

# Nếu độ trải ngang của các mốc câu nhỏ hơn ngần này (so với bề rộng trang)
# thì coi là đề 1 cột. Đề 2 cột có mốc ở cả lề trái lẫn giữa trang.
_SINGLE_COLUMN_SPREAD = 0.15

# Đề 2 cột phải có ít nhất ngần này mốc câu ở MỖI bên. Chỉ dựa vào độ trải
# ngang thì một mốc lệch duy nhất (dòng thụt lề, mốc nằm trong bảng) cũng đủ
# biến trang 1 cột thành 2 cột — khi đó hình canh giữa (tâm x ≈ giữa trang)
# bị xếp sang "cột phải" và gán cho câu cuối cột trái.
_MIN_ANCHORS_PER_COLUMN = 2

# Hình nhỏ hơn ngưỡng này bị bỏ qua khi dò (logo, bullet, đường kẻ).
_MIN_FIGURE_AREA = 2000

# Số mốc tối đa được nhảy qua khi khớp câu của splitter với mốc toạ độ.
# 3 = chịu được splitter bỏ sót/gộp 2 câu liên tiếp, nhưng không đủ xa để
# vượt sang phần khác của đề (mỗi phần >= 4 câu).
_ANCHOR_LOOKAHEAD = 3

_NUMBER_IN_LABEL = re.compile(r"\d{1,3}")


@dataclass(frozen=True)
class QuestionAnchor:
    """Vị trí bắt đầu của một câu hỏi trên trang."""

    page_num: int   # 0-indexed
    label: str      # "Câu 4"
    number: int
    x: float
    y: float
    column: int = 0

    @property
    def key(self) -> str:
        """Định danh ổn định — số câu lặp lại giữa các phần nên phải kèm trang."""
        return f"p{self.page_num + 1}:{self.label}"


def _detect_columns(xs: list[float], page_width: float) -> tuple[int, float]:
    """Đoán số cột từ phân bố hoành độ của các mốc câu.

    Returns
    -------
    (n_columns, split_x)
        ``split_x`` chỉ có nghĩa khi ``n_columns == 2``.
    """
    if not xs:
        return 1, 0.0
    spread = (max(xs) - min(xs)) / max(page_width, 1)
    if spread < _SINGLE_COLUMN_SPREAD:
        return 1, 0.0

    split_x = page_width / 2
    n_left = sum(1 for x in xs if x < split_x)
    n_right = len(xs) - n_left
    if min(n_left, n_right) < _MIN_ANCHORS_PER_COLUMN:
        return 1, 0.0
    return 2, split_x


def question_number_of(label: str | None) -> int | None:
    """"Câu 5" / "Bài 05" / "Câu 5:" → 5. Không có số → None."""
    match = _NUMBER_IN_LABEL.search(label or "")
    return int(match.group(0)) if match else None


def _column_of(x: float, n_columns: int, split_x: float) -> int:
    if n_columns < 2:
        return 0
    return 0 if x < split_x else 1


def extract_question_anchors(doc, n_pages: int) -> list[QuestionAnchor]:
    """Quét text layer, trả về các mốc "Câu N" kèm toạ độ, theo thứ tự đọc.

    Trang scan (không có text layer) sẽ không cho mốc nào — khi đó việc gán
    hình phải quay về cách cũ.
    """
    anchors: list[QuestionAnchor] = []

    for page_num in range(min(n_pages, len(doc))):
        page = doc[page_num]
        page_width = page.rect.width

        found: list[tuple[float, float, str, int]] = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line.get("spans", []))
                match = _ANCHOR_RE.match(text)
                if match:
                    x0, y0 = line["bbox"][0], line["bbox"][1]
                    found.append((y0, x0, f"Câu {match.group(2)}", int(match.group(2))))

        n_columns, split_x = _detect_columns([x for _, x, _, _ in found], page_width)

        page_anchors = [
            QuestionAnchor(
                page_num=page_num,
                label=label,
                number=number,
                x=x,
                y=y,
                column=_column_of(x, n_columns, split_x),
            )
            for y, x, label, number in found
        ]
        # Thứ tự đọc trong trang: hết cột này mới sang cột kia.
        page_anchors.sort(key=lambda a: (a.column, a.y))
        anchors.extend(page_anchors)

        if n_columns > 1:
            logger.debug("📐 Trang %d: layout %d cột", page_num + 1, n_columns)

    return anchors


def _reading_key(page_num: int, column: int, y: float) -> tuple[int, int, float]:
    return (page_num, column, y)


def associate_figures_to_questions(
    doc,
    figures: list,
    n_pages: int,
    anchors: list[QuestionAnchor] | None = None,
) -> dict[str, list]:
    """Gán mỗi hình cho câu hỏi đứng ngay trước nó theo thứ tự đọc.

    Parameters
    ----------
    doc :
        Document PyMuPDF đang mở.
    figures :
        List ``ExtractedImage`` (có ``page_num`` 0-indexed và ``bbox``).
    n_pages :
        Số trang câu hỏi cần xét.
    anchors :
        Cho sẵn để tái sử dụng; nếu None thì tự trích.

    Returns
    -------
    dict
        ``{anchor.key: [figure, ...]}`` — chỉ chứa câu thực sự có hình.
        Hình nằm trước MỌI mốc câu (ví dụ header trang bìa) bị bỏ.
    """
    if anchors is None:
        anchors = extract_question_anchors(doc, n_pages)

    if not anchors:
        logger.info("📐 Không tìm thấy mốc câu nào (đề scan?) — bỏ qua layout association")
        return {}

    # Cột của trang, tính lại để xếp hình vào đúng cột.
    page_columns: dict[int, tuple[int, float]] = {}
    for page_num in range(min(n_pages, len(doc))):
        xs = [a.x for a in anchors if a.page_num == page_num]
        page_columns[page_num] = _detect_columns(xs, doc[page_num].rect.width)

    ordered = sorted(anchors, key=lambda a: _reading_key(a.page_num, a.column, a.y))

    result: dict[str, list] = {}
    n_orphan = 0

    for figure in figures:
        page_num = getattr(figure, "page_num", None)
        bbox = getattr(figure, "bbox", None)
        if page_num is None or not bbox or page_num >= n_pages:
            continue

        x0, y0, x1, y1 = bbox
        if (x1 - x0) * (y1 - y0) < _MIN_FIGURE_AREA:
            continue

        n_columns, split_x = page_columns.get(page_num, (1, 0.0))
        # Dùng tâm hình để quyết định cột — hình thường được canh giữa cột.
        column = _column_of((x0 + x1) / 2, n_columns, split_x)
        # Vị trí dọc cũng lấy TÂM hình, không lấy mép trên: hình "vẽ bên"
        # (đặt bên phải đoạn chữ của câu) hay có mép trên cao hơn dòng
        # "Câu N" vài điểm → so theo y0 sẽ gán nhầm cho câu đứng trước.
        # Hình nằm giữa hai mốc thì tâm cũng nằm giữa, nên ca thường không đổi.
        fig_key = _reading_key(page_num, column, (y0 + y1) / 2)

        # Mốc câu cuối cùng đứng TRƯỚC hình theo thứ tự đọc.
        # Vì `ordered` trải trên nhiều trang, hình ở đầu trang sẽ tự động
        # thuộc về câu bắt đầu từ cuối trang trước.
        owner = None
        for anchor in ordered:
            if _reading_key(anchor.page_num, anchor.column, anchor.y) < fig_key:
                owner = anchor
            else:
                break

        if owner is None:
            n_orphan += 1
            continue

        result.setdefault(owner.key, []).append(figure)

    logger.info(
        "📐 Layout association: %d hình → %d câu (%d hình không có câu đứng trước)",
        sum(len(v) for v in result.values()), len(result), n_orphan,
    )
    return result


def resolve_question_anchor_keys(
    questions: list[dict],
    anchors: list[QuestionAnchor],
) -> list[str | None]:
    """Khớp danh sách câu hỏi của splitter với các mốc đã trích theo toạ độ.

    Cả hai đều ở thứ tự đọc của tài liệu, nên dùng khớp tuần tự tham lam: với
    mỗi câu, quét tới trước tối đa ``_ANCHOR_LOOKAHEAD`` mốc để tìm mốc đầu
    tiên trùng SỐ câu (so số chứ không so chuỗi: splitter có thể ghi "Bài 5",
    "Câu 05", "Câu 5:" cho cùng một mốc).

    Vì sao không khớp theo nhãn đơn thuần?
        Số câu RESTART ở mỗi phần ("Câu 1" xuất hiện ở cả Phần I, II, III), nên
        tra theo nhãn sẽ luôn trúng cái đầu tiên. Con trỏ tiến dần bảo đảm lần
        xuất hiện thứ hai của "Câu 1" khớp với mốc thứ hai.

    Returns
    -------
    list[str | None]
        Cùng độ dài với ``questions``; None nếu không tìm được mốc tương ứng.
    """
    keys: list[str | None] = []
    cursor = 0

    for question in questions:
        number = question_number_of(question.get("question_number"))
        matched: str | None = None
        if number is not None:
            # Chỉ nhìn tới trước một cửa sổ nhỏ. Quét tới hết danh sách thì
            # chỉ cần MỘT mốc bị thiếu (text layer lỗi) là "Câu 5" Phần I sẽ
            # khớp nhầm "Câu 5" Phần III, kéo con trỏ qua cả hai phần và
            # gán HÌNH CỦA CÂU KHÁC cho các câu sau đó.
            window_end = min(cursor + _ANCHOR_LOOKAHEAD, len(anchors))
            for idx in range(cursor, window_end):
                if anchors[idx].number == number:
                    matched = anchors[idx].key
                    cursor = idx + 1
                    break
        # Không khớp → None và GIỮ NGUYÊN con trỏ, để câu kế tiếp vẫn có thể
        # khớp đúng mốc của nó.
        keys.append(matched)

    n_matched = sum(1 for k in keys if k)
    logger.info(
        "📐 Khớp %d/%d câu của splitter với mốc toạ độ", n_matched, len(questions),
    )
    return keys
