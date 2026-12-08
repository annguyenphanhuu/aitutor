"""
Dual OCR Engine — Strategy Pattern.

Provides a unified interface for two OCR backends:
  • CloudVisionOCR  → GPT-4o-mini Vision API (high accuracy, costs money)
  • LocalGOTOCR     → GOT-OCR2.0 local model (free, offline, 580M params)

Usage:
    engine = get_ocr_engine("cloud")   # or "local"
    text = await engine.ocr_image(image_bytes, "image/png")
    pages = await engine.ocr_pdf(pdf_bytes)

Solution Boundary Detection:
    Nhiều đề thi VN đính kèm phần HƯỚNG DẪN GIẢI / ĐÁP ÁN ở cuối PDF.
    ocr_pdf() tự động phát hiện và dừng trước trang đó để:
      - Không OCR phần giải (chatbot chỉ cần câu hỏi)
      - Tiết kiệm API cost
    Dùng PyMuPDF native text scan → hoàn toàn miễn phí, không tốn API.
"""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

from app.config import get_settings
from app.ocr.pdf_executor import run_pdf_task, submit_pdf_task

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Solution Section Keywords ──────────────────────────────────────────────────
# Pattern 1: Tiêu đề rõ ràng (đầu trang) — "HƯỚNG DẪN GIẢI", "ĐÁP ÁN", v.v.
_SOLUTION_HEADER = re.compile(
    r"""(?xi)
    \b(h[uư][ớơ]ng\s+d[aẫ]n\s+gi[aả]i)\b   # HƯỚNG DẪN GIẢI
    | \b([\u0111d][aáà]p\s+[aá]n)\b             # ĐÁP ÁN
    | \b(l[oờ][iy]\s+gi[aả]i)\b              # LỜI GIẢI
    | \b(b[aà]i\s+gi[aả]i)\b                 # BÀI GIẢI
    | \b(gi[aả]i\s+chi\s+ti[eế]t)\b         # GIẢI CHI TIẾT
    | \b(h[uư][ớơ]ng\s+d[aẫ]n)\b            # HƯỚNG DẪN
    | \b(solution[s]?)\b                      # SOLUTIONS (English)
    | \b(answer\s+key)\b                      # ANSWER KEY
    | \b(ph[aầ]n\s+gi[aả]i)\b               # PHẦN GIẢI
    """,
    re.IGNORECASE | re.UNICODE,
)

# Pattern 1b: Tiêu đề "mạnh" — quét TOÀN TRANG (không chỉ N dòng đầu).
#
# Vì sao cần tách riêng khỏi _SOLUTION_HEADER?
#   Nhiều đề đặt "BẢNG ĐÁP ÁN" / "HƯỚNG DẪN GIẢI" ở GIỮA trang cuối của phần
#   câu hỏi (ngay sau chữ "HẾT"), không phải đầu trang → _SOLUTION_CHECK_LINES
#   bỏ sót. Nhưng không thể quét toàn trang bằng _SOLUTION_HEADER vì cụm
#   "đáp án" đứng một mình xuất hiện ngay trong đề bài ("4 phương án lựa chọn",
#   "chọn đáp án đúng") → false positive.
#
#   Các cụm dưới đây đủ đặc trưng để an toàn khi quét toàn trang — với điều
#   kiện chúng là MỘT DÒNG TIÊU ĐỀ: đứng đầu dòng và dòng ngắn. Nếu chỉ tìm cụm
#   ở bất kỳ đâu thì tiêu đề/chân trang kiểu "(Đề thi có hướng dẫn giải chi
#   tiết)", "Tải thêm đề có lời giải chi tiết tại …" ở TRANG 1 sẽ biến trang 1
#   thành boundary → OCR 0 trang, mất cả đề.
_SOLUTION_HEADER_STRONG = re.compile(
    r"""(?xim)
    ^[\s*#\-–—•·:.|\[(]*                             # trang trí đầu dòng, ô bảng "|"
    (?:\\[a-zA-Z]+\*?\{[\s*]*)?                      # \textbf{…} / \section*{…} (OCR ra LaTeX)
    (?:
        b[aả]ng\s+[đd][aáà]p\s+[aá]n                 # BẢNG ĐÁP ÁN
      | h[uư][ớơ]ng\s+d[aẫ]n\s+gi[aả]i               # HƯỚNG DẪN GIẢI
      | [đd][aáà]p\s+[aá]n\s+chi\s+ti[eế]t           # ĐÁP ÁN CHI TIẾT
      | [đd][aáà]p\s+[aá]n\s+tham\s+kh[aả]o          # ĐÁP ÁN THAM KHẢO
      | l[oờ][iy]\s+gi[aả]i\s+chi\s+ti[eế]t          # LỜI GIẢI CHI TIẾT
      | gi[aả]i\s+chi\s+ti[eế]t                      # GIẢI CHI TIẾT
      | answer\s+key                                 # ANSWER KEY
    )\b
    [^\n]{0,60}$                                     # phần còn lại của dòng phải ngắn
    """,
)

# Pattern 1c: "Lời giải" đứng riêng thành một dòng.
# Trang lời giải lặp cụm này nhiều lần (mỗi câu một lần); trang đề bài
# không bao giờ có. Cần >= _LOI_GIAI_MIN_MATCHES lần để tránh false positive.
_LOI_GIAI_LINE = re.compile(
    r"^\s*l[oờ][iy]\s+gi[aả]i\s*[:.]?\s*$",
    re.IGNORECASE | re.UNICODE | re.MULTILINE,
)
_LOI_GIAI_MIN_MATCHES = 2


# ── Answer-key grid detection ─────────────────────────────────────────────────
# Đề scan (ảnh) không có text layer ở phần câu hỏi, nhưng bảng đáp án cuối file
# thường là text thuần gồm toàn số/chữ cái đáp án → không có tiêu đề nào để bắt.
#
# Đặc trưng đo được: gần như 100% token là "dạng đáp án" (A–D, số, Đ/S, 1a…4d),
# trong khi trang câu hỏi hoặc trang lời giải cao nhất chỉ ~30%.
_ANSWER_TOKEN = re.compile(
    r"^(?:[A-Da-d]"                                   # A, B, C, D
    r"|\d{1,2}[a-dA-D]?"                              # 12, 1a, 3d
    r"|[-+]?\d+(?:[.,]\d+)*"                          # 0,57  12.1
    r"|[Đđ]|S|[Đđ][UÚÙ]NG|SAI"  # Đ / S / ĐÚNG / SAI
    r"|[\\/|]+)$",                                    # ký tự kẻ bảng
    re.IGNORECASE | re.UNICODE,
)
# Tỉ lệ token dạng đáp án để coi là trang bảng đáp án.
# Đo trên corpus thật: trang bảng đáp án = 1.00, trang câu hỏi/lời giải <= 0.30.
_ANSWER_GRID_RATIO = 0.90
# Trang phải đủ dày token, tránh bắt nhầm trang gần trắng.
_ANSWER_GRID_MIN_TOKENS = 30


def is_answer_key_page(raw_text: str) -> bool:
    """Trang này có phải bảng đáp án thuần (không tiêu đề) không?

    Dùng cho đề scan: phần câu hỏi là ảnh (không text layer) nên mọi signal
    dựa trên tiêu đề đều vô dụng, nhưng bảng đáp án lại là text thuần.
    """
    tokens = raw_text.split()
    if len(tokens) < _ANSWER_GRID_MIN_TOKENS:
        return False
    n_answer_like = sum(1 for t in tokens if _ANSWER_TOKEN.match(t))
    return n_answer_like / len(tokens) >= _ANSWER_GRID_RATIO


# Pattern 2: Nội dung bước giải (không cần tiêu đề) — xuất hiện ở đầu trang
# Dùng để bắt "a) Đúng.", "Giải:", "Ta có:", v.v. thường gặp trong phần giải không có header
_SOLUTION_BODY = re.compile(
    r"""(?xi)
    ^\s*[a-d][)\.]\s*(đ[uú]ng|đ[uú]ng\.?|sai\.?)\b   # a) Đúng. / b) Sai.
    | ^\s*gi[aả]i\s*:                             # Giải:
    | ^\s*ta\s+có\s*:                              # Ta có:
    | ^\s*ch[uú]ng\s+ta\s+có                      # Chúng ta có
    | ^\s*\+\s+ch[oọ]\s+                           # + Chọn ...
    | ^\s*·\s+ch[oọ]\s+                           # · Chọn
    | ^\s*cách\s+\d+\s*:                           # Cách 1:
    | ^\s*ph\u01b0[oơ]ng\s+pháp\s*:                   # Phương pháp:
    """,
    re.IGNORECASE | re.UNICODE | re.MULTILINE,
)

# Số dòng match tối thiểu để xác nhận là trang giải (tránh false positive)
_SOLUTION_BODY_MIN_MATCHES = 3

# Chỉ kiểm tra N dòng đầu của trang (tiêu đề phần giải thường ở đầu)
_SOLUTION_CHECK_LINES = 8
# Trang có ít hơn N chars → trang trắng / ảnh, bỏ qua kiểm tra
_MIN_CHARS_FOR_SOLUTION_CHECK = 30
# Số dòng cần kiểm tra body (rộng hơn header check)
_BODY_CHECK_LINES = 15
# Trang sớm nhất (0-indexed) được phép là đầu phần giải — xem
# _detect_solution_marker_page: boundary = 0 nghĩa là OCR 0 trang.
_FIRST_SOLUTION_PAGE = 1

# Trên trang có dấu hiệu kết thúc phần đề (tiêu đề phần giải, dòng "HẾT"), nếu
# phía TRƯỚC dấu hiệu (theo thứ tự text) còn từ ngần này ký tự chữ/số trở lên
# thì đó là đuôi của câu hỏi cuối → trang đó vẫn phải được OCR, phần phía trên
# dấu hiệu. Đề 9f2d: đuôi Câu 6 (220 ký tự) nằm trên "BẢNG ĐÁP ÁN" ở trang 5;
# tiêu đề đầu trang (đề 03a1) thì phía trước là 0.
_MIN_QUESTION_CHARS_BEFORE_MARKER = 30

# Dòng "HẾT" khép phần đề: "---- HẾT ----", " HẾT ", "(Hết)".
# Cũng nhận "____HẾT____" (regex \w tính "_" là chữ) và "--- HẾT ĐỀ THI ---".
# Phân biệt hoa/thường có chủ ý: PyMuPDF hay tách chữ "hết." cuối một câu văn
# thành dòng riêng — chữ thường đó không phải dấu kết thúc đề.
_END_OF_QUESTIONS_LINE = re.compile(
    r"^(?:[^\w\n]|_)*(?:HẾT|Hết)(?:\s+(?:ĐỀ|đề)(?:\s+(?:THI|thi))?)?(?:[^\w\n]|_)*$",
    re.MULTILINE,
)

# Khi tìm toạ độ cắt, dòng ngắn hơn ngần này ký tự chữ/số (số trang "Trang
# 5/16", ký hiệu trang trí) không được tính là nội dung câu hỏi cần giữ.
_MIN_CHARS_OF_CONTENT_LINE = 10

# Dòng mở đầu bằng mốc câu ("Câu 1.", "**Câu 2:**", "Bài 3"). Đuôi của một câu
# vắt sang trang mới không bao giờ có mốc này — có thì đó là câu khác, hoặc
# lời giải kiểu "Câu 1. Chọn B. …".
_QUESTION_LINE_START = re.compile(
    r"^(?:[^\w\n]|_)*(?:câu|bài)\s*\d{1,3}\b",
    re.IGNORECASE | re.MULTILINE,
)

# Dải mép trên/dưới trang (tỉ lệ chiều cao) — nơi header/footer/watermark chạy
# lặp nằm. Xem _locate_question_end.
_PAGE_EDGE_BAND = 0.1


def _page_text(page) -> str:
    """Text của trang, chuẩn hoá NFC.

    Một số PDF lưu tiếng Việt dạng tổ hợp (NFD: "E" + dấu mũ + dấu sắc) — khi
    đó "HẾT", "BẢNG ĐÁP ÁN"… viết sẵn trong regex (dạng NFC) không bao giờ khớp.
    """
    return unicodedata.normalize("NFC", page.get_text("text")).strip()


def _alnum_chars(text: str) -> int:
    """Số ký tự chữ/số — không tính khoảng trắng, gạch trang trí, ký hiệu."""
    return sum(1 for ch in text if ch.isalnum())


def _questions_end_mid_page(raw: str) -> bool:
    """Trang có dòng "HẾT" mà phía trước vẫn còn phần câu hỏi?

    Dấu hiệu câu cuối của đề vắt sang trang này rồi mới kết thúc. Phía trước
    "HẾT" phải đủ dài VÀ không có dòng nào mở đầu bằng mốc "Câu N": trang lời
    giải không tiêu đề ("Câu 1. Chọn B. Ta có …") gói gọn trong một trang rồi
    khép bằng "HẾT" cũng có rất nhiều chữ đứng trước dòng HẾT.
    """
    match = _END_OF_QUESTIONS_LINE.search(raw)
    if not match:
        return False
    before = raw[: match.start()]
    return (
        _alnum_chars(before) >= _MIN_QUESTION_CHARS_BEFORE_MARKER
        and not _QUESTION_LINE_START.search(before)
    )


class _SolutionMarker(NamedTuple):
    page: int        # 0-indexed
    mid_page: bool   # phía trước dấu hiệu, trên cùng trang, vẫn còn câu hỏi


@dataclass(frozen=True)
class QuestionRange:
    """Phần câu hỏi của một PDF đề thi.

    ``n_pages`` trang đầu (0 … n_pages-1) chứa câu hỏi. Nếu phần giải bắt đầu
    GIỮA trang cuối đó, ``last_page_cut_y`` là toạ độ y (đơn vị trang PDF) nơi
    phần câu hỏi kết thúc: chỉ phần phía trên y này được OCR, render và lấy
    hình. ``None`` = lấy cả trang.
    """

    n_pages: int
    last_page_cut_y: float | None = None


# ── Question Counter approach ──────────────────────────────────────────────────
# Cấu trúc đề thi Toán THPT chuẩn:
#   Phần I  : 12 câu trắc nghiệm 4 lựa chọn (Câu 1–12)
#   Phần II : 4 câu đúng/sai       (Câu 1–4, mỗi câu 4 ý a,b,c,d)
#   Phần III: 6 câu trả lời ngắn   (Câu 1–6)
#   Tổng: 22 câu (nhưng số thứ tự restart trong mỗi phần)

# Số câu hỏi trong đề thi Toán THPT chuẩn (số thứ tự liên tục)
STANDARD_EXAM_QUESTIONS = 22

# Pattern nhận dạng "Câu X" trong text OCR native
_QUESTION_MARKER = re.compile(
    r"(?:Câu|CAU|câu)\s*(\d{1,2})\s*[:\.\)]",
    re.UNICODE,
)

# Phần III là section cuối cùng của đề (6 câu trả lời ngắn)
PHAN_III_LAST_QUESTION = 6

# Pattern nhận dạng "PHẦN I/II/III" header (các đậnh dạng tiêu đề phần)
_SECTION_HEADER = re.compile(
    r"PH[AẦÂ][NẠN]\s+(I{1,3}|IV|VI{0,3}|\d+)[\s\.,:\.]",
    re.IGNORECASE | re.UNICODE,
)


def _detect_solution_marker_page(doc, n: int) -> _SolutionMarker | None:
    """Pass 1 — tìm trang ĐẦU TIÊN mang dấu hiệu rõ ràng của phần giải.

    Bốn dấu hiệu, xét theo từng trang (trang nào khớp trước thì thắng):

    1. Dòng tiêu đề "mạnh" ở BẤT KỲ đâu trên trang ("BẢNG ĐÁP ÁN", …).
    2. Tiêu đề thường trong _SOLUTION_CHECK_LINES dòng đầu (giữ hành vi cũ).
    3. Cụm "Lời giải" đứng riêng dòng, lặp >= _LOI_GIAI_MIN_MATCHES lần.
    4. Bảng đáp án thuần số/chữ, không tiêu đề (đề scan).

    Chỉ dấu hiệu 1 được xét "giữa trang": tiêu đề mạnh là một dòng tiêu đề rõ
    ràng nên phần chữ đứng trước nó chắc chắn là đuôi câu hỏi. Với 3 (trang
    lời giải chép lại đề rồi mới tới "Lời giải") và 2 (dòng đầu trang hay là
    tên trường/sở) thì chữ đứng trước KHÔNG nói được gì — coi cả trang là
    phần giải như cũ.

    TRANG 1 KHÔNG BAO GIỜ được xét: phần giải không thể bắt đầu trước câu hỏi
    đầu tiên, còn trang 1 lại là nơi hay có tiêu đề kiểu "Đề thi có đáp án /
    hướng dẫn giải chi tiết". Nhận trang 1 làm boundary nghĩa là OCR 0 trang.

    Returns
    -------
    _SolutionMarker | None
        Trang khớp (0-indexed, >= 1) và cờ ``mid_page``; None nếu không trang
        nào khớp.
    """
    for page_num in range(_FIRST_SOLUTION_PAGE, n):
        raw = _page_text(doc[page_num])
        if len(raw) < _MIN_CHARS_FOR_SOLUTION_CHECK:
            continue

        match = _SOLUTION_HEADER_STRONG.search(raw)
        if match:
            mid_page = (
                _alnum_chars(raw[: match.start()]) >= _MIN_QUESTION_CHARS_BEFORE_MARKER
            )
            logger.info(
                "📌 [Header-strong] Phần giải bắt đầu %s trang %d (khớp %r)",
                "GIỮA" if mid_page else "đầu", page_num + 1, match.group(0).strip(),
            )
            return _SolutionMarker(page_num, mid_page)

        non_empty = [line for line in raw.splitlines() if line.strip()]
        first_lines = "\n".join(non_empty[:_SOLUTION_CHECK_LINES])
        if _SOLUTION_HEADER.search(first_lines):
            logger.info(
                "📌 [Header] Boundary tại trang %d. Preview: %r",
                page_num + 1, first_lines[:80].replace("\n", " "),
            )
            return _SolutionMarker(page_num, False)

        n_loi_giai = len(_LOI_GIAI_LINE.findall(raw))
        if n_loi_giai >= _LOI_GIAI_MIN_MATCHES:
            logger.info(
                "📌 [Lời giải] Boundary tại trang %d (%d lần 'Lời giải' đứng riêng dòng)",
                page_num + 1, n_loi_giai,
            )
            return _SolutionMarker(page_num, False)

        if is_answer_key_page(raw):
            logger.info(
                "📌 [Answer-grid] Boundary tại trang %d (bảng đáp án thuần, không tiêu đề)",
                page_num + 1,
            )
            return _SolutionMarker(page_num, False)

    return None


def detect_solution_boundary(doc, max_pages: int) -> int:
    """Số trang đầu của PDF chứa câu hỏi, ước lượng CHỈ từ text (không cần
    toạ độ) — OCR trang 0 … kết quả-1.

    Trang cuối trong số đó có thể chỉ có câu hỏi ở phần trên (phần giải bắt
    đầu giữa trang). Pipeline dùng :func:`detect_question_range`: nó xét thêm
    toạ độ ở trang đó, nên có thể ra ít hơn một trang (phía trên dấu hiệu chỉ
    là header/footer) và biết chỗ cắt.
    Bằng ``min(len(doc), max_pages)`` nếu không tìm thấy phần giải.
    """
    return _detect_question_pages(doc, max_pages)[0]


def detect_question_range(doc, max_pages: int) -> QuestionRange:
    """Như :func:`detect_solution_boundary`, kèm toạ độ cắt ở trang cuối.

    ``doc`` phải là ``fitz.Document`` thật (cần toạ độ từng dòng chữ).
    """
    n_pages, partial = _detect_question_pages(doc, max_pages)
    if not partial:
        return QuestionRange(n_pages)

    # Trang ranh giới luôn >= trang 2 (xem _FIRST_SOLUTION_PAGE) → có trang trước.
    page_idx = n_pages - 1
    prev_page = doc[page_idx - 1] if page_idx >= 1 else None
    end = _locate_question_end(doc[page_idx], prev_page)
    if not end.has_questions:
        logger.info(
            "📐 Trang %d: phía trên dấu hiệu phần giải chỉ có header/footer "
            "→ phần giải bắt đầu đầu trang, bỏ cả trang",
            n_pages,
        )
        return QuestionRange(n_pages - 1)
    if end.cut_y is None:
        logger.info(
            "📐 Trang %d: phần giải bắt đầu giữa trang nhưng không cắt ngang được "
            "(bố cục nhiều cột / trang xoay?) → lấy cả trang",
            n_pages,
        )
    return QuestionRange(n_pages, end.cut_y)


class _TextLine(NamedTuple):
    y0: float
    y1: float
    text: str
    horizontal: bool

    @property
    def mid_y(self) -> float:
        return (self.y0 + self.y1) / 2


def _text_lines(page) -> list[_TextLine]:
    """Các dòng chữ của trang, theo thứ tự text (thứ tự trong content stream)."""
    lines: list[_TextLine] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = unicodedata.normalize(
                "NFC", "".join(span["text"] for span in line.get("spans", [])),
            ).strip()
            if not text:
                continue
            dir_x, dir_y = line.get("dir", (1.0, 0.0))
            lines.append(_TextLine(
                line["bbox"][1], line["bbox"][3], text,
                horizontal=dir_x > 0.99 and abs(dir_y) < 0.01,
            ))
    return lines


def _running_text_key(text: str) -> str:
    """Khoá so header/footer giữa hai trang: chỉ giữ chữ cái. Bỏ chữ số vì
    số trang đổi theo trang ("Trang 4/8" → "Trang 5/8")."""
    return "".join(ch for ch in text.lower() if ch.isalpha())


class _QuestionEnd(NamedTuple):
    has_questions: bool        # phía trên dấu hiệu có nội dung câu hỏi thật
    cut_y: float | None        # None = không cắt ngang được → lấy cả trang


def _locate_question_end(page, prev_page=None) -> _QuestionEnd:
    """Trên trang mà TEXT cho thấy phần giải bắt đầu giữa trang: xác nhận
    bằng toạ độ, và tìm chỗ phần câu hỏi kết thúc.

    Dấu hiệu là dòng ĐẦU TIÊN (theo thứ tự text) là dòng "HẾT" hoặc tiêu đề
    mạnh của phần giải. Ba kết quả:

    - ``has_questions=False`` — phía trên dấu hiệu chỉ có header/footer: phần
      giải bắt đầu ở đầu trang, bỏ cả trang. Thứ tự text không nói được điều
      này: PDF ghi header/footer/watermark lên ĐẦU content stream thì phía
      trước tiêu đề luôn "có chữ", dù tiêu đề nằm sát đỉnh trang.
    - ``cut_y=None`` — không cắt ngang được → lấy cả trang: đề 2 cột (dòng nội
      dung đứng TRƯỚC dấu hiệu theo thứ tự text lại nằm THẤP hơn nó: tiêu đề ở
      cột phải, cột trái còn câu hỏi), trang bị xoay, hoặc không thấy dòng
      dấu hiệu.
    - còn lại — ``cut_y`` là mép trên dòng dấu hiệu.

    Không bao giờ được tính là nội dung: chữ xoay (watermark chéo, nhãn dọc
    lề), dòng ở dải mép trang mà (bỏ chữ số) cũng có ở ``prev_page`` (header/
    footer chạy lặp), và dòng nằm dưới dấu hiệu trong dải footer.
    """
    if page.rotation:
        # get_text trả toạ độ của trang CHƯA xoay, còn clip lúc render tính
        # theo trang ĐÃ xoay — cắt ngang theo y sẽ cắt nhầm dải.
        return _QuestionEnd(True, None)

    height = page.rect.height
    footer_top = height * (1 - _PAGE_EDGE_BAND)
    prev_keys = (
        {_running_text_key(line.text) for line in _text_lines(prev_page)}
        if prev_page is not None else set()
    )

    def is_running_element(line: _TextLine) -> bool:
        """Header/footer/watermark lặp lại mọi trang, không phải nội dung."""
        if not line.horizontal:
            return True
        at_edge = line.mid_y < height * _PAGE_EDGE_BAND or line.mid_y > footer_top
        return at_edge and _running_text_key(line.text) in prev_keys

    lines = [line for line in _text_lines(page) if not is_running_element(line)]
    for idx, marker in enumerate(lines):
        if not (
            _END_OF_QUESTIONS_LINE.search(marker.text)
            or _SOLUTION_HEADER_STRONG.search(marker.text)
        ):
            continue

        cut_y = marker.y0
        question_chars = 0
        two_columns = False
        for line in lines[:idx]:
            if line.mid_y < cut_y:
                question_chars += _alnum_chars(line.text)
            elif line.mid_y <= footer_top:
                # Đứng trước dấu hiệu mà lại nằm thấp hơn, và không phải
                # footer: cột trái của đề 2 cột (tiêu đề ở cột phải).
                question_chars += _alnum_chars(line.text)
                two_columns = two_columns or (
                    _alnum_chars(line.text) >= _MIN_CHARS_OF_CONTENT_LINE
                )
            # còn lại: nằm ở dải footer → footer ghi sớm trong content stream.

        if question_chars < _MIN_QUESTION_CHARS_BEFORE_MARKER:
            return _QuestionEnd(False, None)
        return _QuestionEnd(True, None if two_columns else cut_y)

    # Text thấy dấu hiệu nhưng không dòng nào khớp (PyMuPDF chia dòng khác
    # nhau giữa 2 chế độ) → an toàn: lấy cả trang.
    return _QuestionEnd(True, None)


def _detect_question_pages(doc, max_pages: int) -> tuple[int, bool]:
    """Phát hiện phần câu hỏi bằng PyMuPDF native text.

    Chạy 2 pass:

    **Pass 1 — marker scan** (:func:`_detect_solution_marker_page`): tìm trang
    đầu tiên có dấu hiệu rõ ràng của phần giải.

    **Pass 2 — structure scan**, CHỈ trên các trang trước kết quả pass 1:

      - Signal 2 (**Câu 22**): đề 1 mã, số thứ tự liên tục đến 22
        → trang sau trang cuối chứa Câu 22 là boundary.
      - Signal 3 (**PHẦN I/II/III + Câu cuối**): PHẦN III kết thúc tại Câu 6
        → trang sau trang cuối chứa PHẦN III + Câu 6 là boundary.
        Lấy lần *cuối* để hỗ trợ đề 2 mã (PHẦN III xuất hiện 2 lần).

    Vì sao pass 2 phải bị giới hạn bởi pass 1?
        Phần lời giải lặp lại NGUYÊN cấu trúc đề ("PHẦN III ... Câu 6"), nên
        nếu quét toàn file thì "lần cuối" sẽ rơi vào cuối phần lời giải →
        boundary = hết file → OCR luôn cả phần giải, gấp đôi chi phí.

    Câu cuối của đề có thể kết thúc GIỮA trang ranh giới (đề 9f2d: đuôi Câu 6
    nằm trên "BẢNG ĐÁP ÁN" ở trang 5). Khi đó trang ranh giới vẫn được tính là
    trang câu hỏi — bỏ cả trang thì câu cuối mất phần đề hỏi, không giải được.

    Chi phí: 0 API calls — PyMuPDF get_text() miễn phí.

    Returns
    -------
    (n_pages, last_page_partial)
        OCR trang 0 … n_pages-1; ``last_page_partial`` = trang cuối chỉ có câu
        hỏi ở phần trên, phần dưới là phần giải.
    """
    n = min(len(doc), max_pages)

    # ── Pass 1: marker scan ──────────────────────────────────────────────
    marker = _detect_solution_marker_page(doc, n)

    # Structure scan chỉ được nhìn vùng câu hỏi, không nhìn phần giải: dừng
    # TRƯỚC trang marker (kể cả khi marker ở giữa trang).
    scan_limit = marker.page if marker is not None else n

    last_q22_page = None       # Signal 2: trang cuối thấy Câu 22
    last_phan3_q6_page = None  # Signal 3: trang cuối thấy PHẦN III + Câu 6
    in_phan3 = False           # Đang trong PHẦN III?

    # ── Pass 2: structure scan ───────────────────────────────────────────
    for page_num in range(scan_limit):
        page = doc[page_num]
        raw = _page_text(page)

        if len(raw) < _MIN_CHARS_FOR_SOLUTION_CHECK:
            continue

        # ── Signal 2 & 3: Phân tích section và số câu ─────────────────
        # Cập nhật trạng thái section từ header trên trang này
        raw_upper = raw.upper()
        sections_on_page = _SECTION_HEADER.findall(raw_upper)
        if sections_on_page:
            last_sec = sections_on_page[-1].strip()
            if "III" in last_sec or last_sec == "3":
                in_phan3 = True
                logger.debug("📄 Page %d: vào PHẦN III", page_num + 1)
            elif last_sec in ("I", "1", "II", "2"):
                # PHẦN I hoặc PHẦN II → chưa/không còn trong PHẦN III
                in_phan3 = False

        q_numbers = [int(m) for m in _QUESTION_MARKER.findall(raw)]
        if not q_numbers:
            continue

        max_q = max(q_numbers)

        # Signal 2: đề 1 mã, số thứ tự liên tục đến 22
        if max_q >= STANDARD_EXAM_QUESTIONS:
            last_q22_page = page_num
            logger.debug("📄 Page %d: thấy Câu 22+", page_num + 1)

        # Signal 3: đang trong PHẦN III và thấy Câu 6 (câu cuối PHẦN III)
        if in_phan3 and PHAN_III_LAST_QUESTION in q_numbers:
            last_phan3_q6_page = page_num
            logger.debug(
                "📄 Page %d: PHẦN III + Câu %d → cập nhật last_phan3_q6_page",
                page_num + 1, PHAN_III_LAST_QUESTION,
            )

    # ── Tổng hợp kết quả ─────────────────────────────────────────────
    # Structure signal chỉ được thu hẹp thêm so với marker, không nới rộng.
    # Ưu tiên Signal 3 (section-based, chính xác hơn), rồi Signal 2 (dự phòng).
    for last_page, tag, what in (
        (last_phan3_q6_page, "Section", "PHẦN III Câu 6"),
        (last_q22_page, "Q-Count", "Câu 22"),
    ):
        if last_page is None:
            continue
        boundary = last_page + 1
        if boundary >= scan_limit:
            continue

        # Câu cuối có thể vắt sang trang kế. Có dòng "HẾT" với phần đề đứng
        # trước nó ở trang kế → câu hỏi kết thúc GIỮA trang đó, phải giữ trang.
        partial = _questions_end_mid_page(_page_text(doc[boundary]))
        n_question_pages = boundary + 1 if partial else boundary
        logger.info(
            "📌 [%s] %s tại trang %d%s → OCR 1→%d.",
            tag, what, last_page + 1,
            f", câu cuối kết thúc giữa trang {boundary + 1} (dòng HẾT)" if partial else "",
            n_question_pages,
        )
        return n_question_pages, partial

    if marker is not None:
        if marker.mid_page:
            return marker.page + 1, True
        return marker.page, False

    # Không tìm thấy signal → OCR toàn bộ (an toàn)
    logger.info(
        "📄 Không tìm thấy boundary trong %d trang → OCR toàn bộ %d trang.", n, n,
    )
    return n, False


# Tiền tố chuỗi lỗi mà các engine trả về THAY VÌ raise
# (CloudVisionOCR: "[Lỗi OCR từ Cloud Vision API: …]", GOT-OCR: "[Lỗi OCR Local: …]").
# Chuỗi lỗi thường dài > MIN_PAGE_CHARS, nên nếu không lọc thì retry coi là
# thành công và thông báo lỗi lọt vào text đề.
OCR_ERROR_PREFIX = "[Lỗi OCR"

_END_OF_EXAM_TAG = "<END_OF_EXAM>"


def is_ocr_error(text: str) -> bool:
    """Kết quả này là thông báo lỗi của engine, không phải nội dung trang?"""
    return text.lstrip().startswith(OCR_ERROR_PREFIX)


def join_page_texts(page_texts: list[str]) -> str:
    """Ghép kết quả ``ocr_pdf`` thành một text có nhãn "[Trang N]".

    Nhãn lấy theo VỊ TRÍ trong list (= số trang thật trong PDF); trang rỗng
    bị bỏ khỏi text nhưng không làm lệch số của các trang sau.
    """
    return "\n\n---\n\n".join(
        f"[Trang {i + 1}]\n{text}" for i, text in enumerate(page_texts) if text.strip()
    )


# ── Các thao tác PyMuPDF — chỉ được gọi qua app.ocr.pdf_executor ─────────────


def _open_pdf(pdf_bytes: bytes):
    import fitz

    return fitz.open(stream=pdf_bytes, filetype="pdf")


def _question_range(doc, max_pages: int) -> QuestionRange:
    """Dò phần câu hỏi cần OCR (kèm log)."""
    total_pages = len(doc)
    question_range = detect_question_range(doc, max_pages)
    n_pages = question_range.n_pages
    cut_note = (
        f" (trang {n_pages} chỉ lấy phần trên y={question_range.last_page_cut_y:.0f})"
        if question_range.last_page_cut_y is not None else ""
    )

    if n_pages < total_pages:
        logger.info(
            "📄 PDF: %d trang tổng | OCR trang 1–%d (câu hỏi)%s | "
            "Bỏ qua trang %d–%d (phần giải/đáp án)",
            total_pages, n_pages, cut_note, n_pages + 1, total_pages,
        )
    elif total_pages > max_pages:
        logger.warning(
            "PDF có %d trang, giới hạn OCR %d trang (MAX_EXAM_PAGES). "
            "Không phát hiện phần giải.",
            total_pages, n_pages,
        )
    else:
        logger.info(
            "📄 PDF: %d trang, OCR toàn bộ %d trang%s",
            total_pages, n_pages, cut_note,
        )
    return question_range


def render_page_png(doc, page_num: int, dpi: int, clip_bottom: float | None = None) -> bytes:
    """Render một trang thành PNG; ``clip_bottom`` = chỉ lấy phần phía trên y đó
    (trang ranh giới mà nửa dưới là phần giải — xem :class:`QuestionRange`).

    Chỉ gọi trên luồng PyMuPDF (``app.ocr.pdf_executor``).
    """
    import fitz

    page = doc[page_num]
    clip = None
    if clip_bottom is not None:
        clip = fitz.Rect(page.rect.x0, page.rect.y0, page.rect.x1, clip_bottom)
    return page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")


def _discard_future(fut: asyncio.Future | None) -> None:
    """Bỏ một Future render không còn cần, không để asyncio cảnh báo
    "exception was never retrieved"."""
    if fut is None:
        return
    if not fut.done():
        fut.cancel()
    elif not fut.cancelled():
        fut.exception()


class OCRStrategy(ABC):
    """Base interface for all OCR engines."""

    @abstractmethod
    async def ocr_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        is_exam: bool = False,
        detail: str | None = None,
    ) -> str:
        """OCR a single image, return text with LaTeX formatting.

        ``detail`` là gợi ý độ phân giải cho engine hỗ trợ (Cloud Vision:
        ``"original"`` = không thu nhỏ ảnh). Engine không hỗ trợ thì bỏ qua.
        """
        ...

    # Minimum chars expected per page — below this, OCR likely failed
    MIN_PAGE_CHARS = 100
    MAX_OCR_RETRIES = 2

    # 300 DPI: trang A4 = 2481×3508 px (8.7M px) — vừa dưới trần 10.24M px của
    # mức detail "original", tức là độ phân giải cao nhất model đọc được.
    OCR_DPI = 300

    # Retry phải đổi ảnh mà model THỰC SỰ nhìn thấy. Tăng DPI không làm được:
    # mặc định Vision API thu ảnh về cạnh dài 2048 px, nên 300/400/500 DPI đều
    # thành cùng một ảnh. "original" bỏ bước thu nhỏ đó (tới 6000 px) → model
    # đọc ảnh 300 DPI ở độ phân giải gốc. Tốn token hơn nhiều nên chỉ dùng
    # cho lần retry, không dùng cho lần đầu.
    RETRY_DETAIL = "original"
    # Chờ attempt × giây này trước mỗi lần retry (1s, 2s).
    RETRY_BACKOFF_SECONDS = 1.0

    async def _ocr_attempt(
        self,
        page_num: int,
        img_bytes: bytes,
        detail: str | None,
    ) -> tuple[str, bool]:
        """Một lần gọi OCR. Chuỗi lỗi của engine được coi là kết quả rỗng.

        Returns ``(text, is_end)``; ``is_end`` = trang này đã sang phần giải
        (VLM gắn thẻ, hoặc text OCR có dòng tiêu đề phần giải).
        """
        raw = await self.ocr_image(
            img_bytes, mime_type="image/png", is_exam=True, detail=detail,
        )
        if is_ocr_error(raw):
            logger.warning("⚠️ OCR page %d lỗi: %s", page_num + 1, raw[:200])
            return "", False

        text, is_end = raw, False
        if _END_OF_EXAM_TAG in text:
            # Prompt bảo đặt thẻ NGAY SAU phần đề → mọi thứ phía sau thẻ (bảng
            # đáp án, lời giải mà VLM vẫn lỡ chép) không thuộc đề.
            text, is_end = text.split(_END_OF_EXAM_TAG, 1)[0].strip(), True

        # Lưới an toàn khi VLM chép cả tiêu đề phần giải và phần sau nó (đề
        # scan không có text layer để dò trước; trang ranh giới không cắt
        # ngang được): bỏ từ tiêu đề trở đi. Trang 1 được miễn, cùng lý do như
        # _detect_solution_marker_page (tiêu đề bìa "… hướng dẫn giải chi tiết").
        if page_num >= _FIRST_SOLUTION_PAGE:
            header = _SOLUTION_HEADER_STRONG.search(text)
            if header:
                logger.info(
                    "✂️ OCR trang %d có tiêu đề phần giải %r → bỏ phần từ đó trở đi",
                    page_num + 1, header.group(0).strip(),
                )
                text, is_end = text[: header.start()].rstrip(), True
        return text, is_end

    async def _ocr_page_with_retry(
        self,
        page_num: int,
        img_bytes: bytes,
    ) -> tuple[str, bool]:
        """OCR một trang; nếu kết quả ngắn bất thường thì retry ở detail gốc.

        Giữ lại kết quả DÀI NHẤT qua các lần thử — một lần retry lỗi hoặc ngắn
        hơn không được xoá mất phần chữ đã đọc được.

        Returns
        -------
        (text, is_end)
            ``is_end`` = True nếu VLM báo đã sang phần đáp án/lời giải.
        """
        best, is_end = await self._ocr_attempt(page_num, img_bytes, detail=None)
        if is_end:
            logger.info(
                "🛑 Phát hiện phần Đáp án/Giải chi tiết tại trang %d. Dừng OCR.",
                page_num + 1,
            )
            return best, True

        for attempt in range(1, self.MAX_OCR_RETRIES + 1):
            if len(best.strip()) >= self.MIN_PAGE_CHARS:
                break
            logger.warning(
                "⚠️ OCR page %d chỉ ra %d ký tự (min=%d), retry %d/%d với detail=%s...",
                page_num + 1, len(best.strip()), self.MIN_PAGE_CHARS,
                attempt, self.MAX_OCR_RETRIES, self.RETRY_DETAIL,
            )
            await asyncio.sleep(attempt * self.RETRY_BACKOFF_SECONDS)
            text, is_end = await self._ocr_attempt(
                page_num, img_bytes, detail=self.RETRY_DETAIL,
            )
            if is_end:
                logger.info(
                    "🛑 Phát hiện phần Đáp án/Giải chi tiết tại trang %d. Dừng OCR.",
                    page_num + 1,
                )
                return text, True
            if len(text.strip()) > len(best.strip()):
                best = text

        if len(best.strip()) < self.MIN_PAGE_CHARS:
            logger.error(
                "❌ OCR page %d vẫn chỉ %d ký tự sau khi retry",
                page_num + 1, len(best.strip()),
            )
        return best, False

    async def ocr_pdf(self, pdf_bytes: bytes) -> list[str]:
        """Convert PDF → images → OCR chỉ phần câu hỏi.

        Pipeline:
          1. Pre-scan với PyMuPDF native text (miễn phí) để phát hiện
             trang bắt đầu phần GIẢI / ĐÁP ÁN → dừng trước đó. Nếu phần giải
             bắt đầu giữa trang, trang đó chỉ được render phần phía trên.
          2. Áp dụng MAX_EXAM_PAGES limit.
          3. OCR từng trang câu hỏi bằng Vision API. Trang kế tiếp được render
             sẵn trong lúc chờ OCR trang hiện tại (chỉ giữ tối đa 2 ảnh trong RAM).
          4. Retry với detail gốc nếu trang trả về quá ít ký tự.

        Mọi thao tác PyMuPDF đi qua luồng PyMuPDF riêng (xem pdf_executor) —
        không chặn event loop, và không bao giờ chạy MuPDF song song.

        Returns
        -------
        list[str]
            Phần tử thứ i là text của trang i+1. Trang trống hoặc OCR thất bại
            là ``""`` (vẫn giữ chỗ) — dùng :func:`join_page_texts` để ghép.
        """
        try:
            import fitz  # noqa: F401  — kiểm tra dependency sớm
        except ImportError:
            return ["[Lỗi: PyMuPDF chưa được cài. Chạy: pip install PyMuPDF]"]

        page_texts: list[str] = []
        pending: asyncio.Future | None = None
        doc = await run_pdf_task(_open_pdf, pdf_bytes)
        try:
            # ── Step 1: Detect boundary (free pre-scan) ──────────────────────
            question_range = await run_pdf_task(
                _question_range, doc, settings.MAX_EXAM_PAGES,
            )
            n_pages = question_range.n_pages

            def submit_render(page_num: int) -> asyncio.Future:
                # Trang ranh giới: chỉ gửi phần câu hỏi, không để VLM thấy
                # bảng đáp án / lời giải ở nửa dưới trang.
                clip_bottom = (
                    question_range.last_page_cut_y if page_num == n_pages - 1 else None
                )
                return submit_pdf_task(
                    render_page_png, doc, page_num, self.OCR_DPI, clip_bottom,
                )

            # ── Step 2: OCR each question page ───────────────────────────────
            if n_pages:
                pending = submit_render(0)
            for page_num in range(n_pages):
                img_bytes = await pending
                pending = submit_render(page_num + 1) if page_num + 1 < n_pages else None

                text, is_end = await self._ocr_page_with_retry(page_num, img_bytes)
                # Luôn giữ chỗ, kể cả trang rỗng/lỗi: người gọi đánh nhãn
                # "[Trang i+1]" và tính số trang render theo vị trí trong list.
                # Bỏ trang rỗng thì mọi trang sau bị lệch số → figure_pages
                # trỏ nhầm trang, còn trang cuối không được render ảnh.
                page_texts.append(text)

                logger.debug("OCR page %d/%d done (%d chars)", page_num + 1, n_pages, len(text))

                if is_end:
                    break
        finally:
            # Executor chỉ có 1 luồng, chạy theo thứ tự → close() luôn chạy SAU
            # lần render đang dở (nếu có), không cần chờ nó xong ở đây.
            _discard_future(pending)
            await run_pdf_task(doc.close)

        return page_texts


class CloudVisionOCR(OCRStrategy):
    """Option A: GPT-4o-mini Vision (Cloud API).

    Trade-offs:
      ✅ Best accuracy for Vietnamese math + LaTeX
      ✅ Understands graphs and figures
      ❌ ~$0.01–0.03/page
      ❌ Requires internet
    """

    async def ocr_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        is_exam: bool = False,
        detail: str | None = None,
    ) -> str:
        import base64
        from openai import AsyncOpenAI, BadRequestError

        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        
        prompt = (
            "Bạn là một hệ thống OCR chuyên dụng cho Toán học THPT. "
            "Hãy trích xuất toàn bộ văn bản và công thức toán học từ ảnh một cách chính xác nhất. "
            "Sử dụng chuẩn định dạng LaTeX cho TẤT CẢ các công thức, ký hiệu toán học. "
            "Bảo toàn nguyên vẹn tiếng Việt, cấu trúc đoạn văn và câu hỏi. "
        )
        if is_exam:
            prompt += (
                "\nĐây là một trang đề thi. Hãy trình bày rõ ràng từng câu hỏi và các đáp án A, B, C, D. "
                "CHỈ ĐƯỢC THÊM THẺ <END_OF_EXAM> NẾU BẠN CHẮC CHẮN NHÌN THẤY MỘT TIÊU ĐỀ LỚN CHUYỂN PHẦN NHƯ 'HƯỚNG DẪN GIẢI', 'ĐÁP ÁN CHI TIẾT', 'BẢNG ĐÁP ÁN'. "
                "Khi gặp tiêu đề đó: chép đầy đủ phần đề nằm TRƯỚC nó, đặt thẻ <END_OF_EXAM> ngay sau, "
                "và KHÔNG chép tiêu đề cũng như mọi nội dung phía sau (bảng đáp án, lời giải). "
                "Tuyệt đối KHÔNG thêm thẻ này nếu chỉ thấy các từ 'đáp án', 'phương án' nằm bên trong nội dung của một câu hỏi bình thường."
            )

        async def _request(image_detail: str | None) -> str:
            image_url: dict = {"url": f"data:{mime_type};base64,{base64_image}"}
            if image_detail:
                image_url["detail"] = image_detail
            response = await client.chat.completions.create(
                model=settings.VISION_LLM_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": image_url},
                        ],
                    }
                ],
                max_completion_tokens=2500,
                temperature=0.1,
            )
            return response.choices[0].message.content or ""

        try:
            try:
                return await _request(detail)
            except BadRequestError as e:
                if not detail:
                    raise
                # Model/endpoint không nhận mức detail này → thử lại với mặc
                # định thay vì làm hỏng cả lần retry.
                logger.warning(
                    "CloudVisionOCR: detail=%r bị từ chối (%s) → thử lại với detail mặc định",
                    detail, e,
                )
                return await _request(None)
        except Exception as e:
            logger.error("CloudVisionOCR error: %s", e)
            return f"{OCR_ERROR_PREFIX} từ Cloud Vision API: {e}]"


class LocalGOTOCR(OCRStrategy):
    """Option B: GOT-OCR2.0 (Local, offline, free).

    Trade-offs:
      ✅ Completely free
      ✅ Offline / privacy-preserving
      ❌ Needs GPU for speed (CPU works but ~5x slower)
      ❌ Vietnamese support is limited
    """

    async def ocr_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        is_exam: bool = False,
        detail: str | None = None,  # GOT-OCR không có tham số tương ứng → bỏ qua
    ) -> str:
        from app.ocr.got_ocr import get_got_ocr
        return await get_got_ocr().process_image(image_bytes)


# ── Factory ───────────────────────────────────────────────────────────────────

def get_ocr_engine(engine: str | None = None) -> OCRStrategy:
    """Factory method — select OCR engine by name.

    Parameters
    ----------
    engine : str
        "cloud" → GPT-4o-mini Vision (configured default)
        "local" → GOT-OCR2.0
    """
    engine = engine or settings.OCR_ENGINE
    if engine == "local":
        return LocalGOTOCR()
    return CloudVisionOCR()
