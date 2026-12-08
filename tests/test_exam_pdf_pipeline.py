"""Regression tests cho pipeline OCR đề thi, chạy trên PDF thật trong data/exams/.

Toàn bộ test ở đây OFFLINE — chỉ dùng PyMuPDF, không gọi Vision API.

Ba PDF trong repo phủ đúng ba dạng đề khó:
  • 03a1…  digital, tiêu đề "HƯỚNG DẪN GIẢI CHI TIẾT" ở ĐẦU trang 5
  • 9f2d…  digital, "BẢNG ĐÁP ÁN" nằm GIỮA trang 5 (ngay sau chữ HẾT) — phía
           trên nó là đuôi Câu 6 Phần III (phần đề hỏi "hãy tính giá trị …")
  • 4115…  SCAN (4 trang đầu không có text layer), bảng đáp án thuần số ở trang 5

Trước khi sửa, hai file sau cùng đều bị OCR trọn vẹn cả phần lời giải.
"""

from __future__ import annotations

import os
import unicodedata

import pytest

fitz = pytest.importorskip("fitz", reason="PyMuPDF chưa được cài")

# Các import dưới đây phải nằm sau importorskip("fitz") ở trên.
from app.ocr.image_extractor import extract_images_from_pdf  # noqa: E402
from app.ocr.ocr_strategy import (  # noqa: E402
    OCRStrategy,
    QuestionRange,
    _locate_question_end,
    detect_question_range,
    detect_solution_boundary,
    is_answer_key_page,
    is_ocr_error,
)
from app.ocr.question_splitter import QuestionSplitter  # noqa: E402

EXAM_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "exams"
)

# (filename, tổng số trang, số trang câu hỏi mong đợi)
REAL_EXAMS = [
    ("03a1a1a17294463cb4667ef9b6c3b34b.pdf", 15, 4),
    ("41158149ae5a40ec9e7635e4ea4eb815.pdf", 8, 4),
    # Trang 5 có đuôi Câu 6 phía trên "BẢNG ĐÁP ÁN" → phải OCR (phần trên).
    ("9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf", 16, 5),
]


def _pdf_path(name: str) -> str:
    path = os.path.join(EXAM_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"Không tìm thấy PDF mẫu: {name}")
    return path


# ── Boundary detection ────────────────────────────────────────────────────────


@pytest.mark.parametrize("name,total_pages,expected_boundary", REAL_EXAMS)
def test_boundary_stops_before_solution_section(name, total_pages, expected_boundary):
    """Boundary phải dừng trước phần lời giải, không OCR hết file."""
    doc = fitz.open(_pdf_path(name))
    try:
        assert len(doc) == total_pages
        assert detect_solution_boundary(doc, max_pages=20) == expected_boundary
    finally:
        doc.close()


@pytest.mark.parametrize("name,total_pages,_expected", REAL_EXAMS)
def test_boundary_never_returns_whole_document(name, total_pages, _expected):
    """Bug cũ: phần lời giải lặp lại 'PHẦN III + Câu 6' nên last_phan3_q6_page
    bị ghi đè bằng trang gần cuối → boundary = hết file → OCR gấp đôi."""
    doc = fitz.open(_pdf_path(name))
    try:
        assert detect_solution_boundary(doc, max_pages=20) < len(doc)
    finally:
        doc.close()


def test_boundary_respects_max_pages():
    """max_pages vẫn là trần cứng."""
    name = REAL_EXAMS[0][0]
    doc = fitz.open(_pdf_path(name))
    try:
        assert detect_solution_boundary(doc, max_pages=2) <= 2
    finally:
        doc.close()


# ── Boundary: không được bắt nhầm cụm "lời giải chi tiết" trong câu chữ ──────


class _FakePage:
    def __init__(self, text: str):
        self._text = text

    def get_text(self, kind: str = "text") -> str:
        return self._text


_QUESTION_BODY = "\n".join(
    f"Câu {i}: Cho hàm số y = x^2 + {i}x. Tìm giá trị lớn nhất trên đoạn [0; 3].\n"
    "A. 1  B. 2  C. 3  D. 4"
    for i in range(1, 7)
)


@pytest.mark.parametrize("page1_extra", [
    # Tiêu đề trang bìa — code cũ cũng đã trả về 0 (OCR 0 trang)
    "SỞ GD&ĐT ABC\nĐỀ THI THỬ TỐT NGHIỆP THPT 2025\n(Đề thi có hướng dẫn giải chi tiết)\n",
    # Chân trang / watermark — hồi quy do quét tiêu đề mạnh toàn trang
    "Tải thêm đề thi có lời giải chi tiết tại website abc.vn\n",
    # Hướng dẫn làm bài tự luận
    "ĐỀ KIỂM TRA GIỮA KỲ\nHọc sinh trình bày lời giải chi tiết vào giấy thi.\n",
    # Đề chỉ ghi "có đáp án" ở dòng đầu
    "ĐỀ THI CÓ ĐÁP ÁN\n",
])
def test_boundary_never_lands_on_first_page(page1_extra):
    """Trang 1 không bao giờ là đầu phần giải: boundary = 0 nghĩa là OCR 0
    trang và mất cả đề."""
    doc = [
        _FakePage(page1_extra + _QUESTION_BODY),
        _FakePage(_QUESTION_BODY),
        _FakePage("HƯỚNG DẪN GIẢI\n" + _QUESTION_BODY),
        _FakePage(_QUESTION_BODY),
    ]
    assert detect_solution_boundary(doc, max_pages=20) == 2


def test_strong_header_inside_sentence_is_ignored():
    """Cụm "giải chi tiết" giữa câu (không phải dòng tiêu đề) không được
    cắt phần câu hỏi ở trang 2."""
    doc = [
        _FakePage(_QUESTION_BODY),
        _FakePage(_QUESTION_BODY + "\nXem thêm đề có giải chi tiết tại abc.vn"),
        _FakePage(_QUESTION_BODY),
        _FakePage("BẢNG ĐÁP ÁN\n" + " ".join(f"{i}A" for i in range(1, 23))),
    ]
    assert detect_solution_boundary(doc, max_pages=20) == 3


def test_strong_header_mid_page_keeps_the_questions_above_it():
    """Dòng "BẢNG ĐÁP ÁN" giữa trang (sau chữ HẾT) vẫn phải bắt được, NHƯNG
    trang đó vẫn là trang câu hỏi: bỏ cả trang thì mất các câu phía trên."""
    doc = [
        _FakePage(_QUESTION_BODY),
        _FakePage(_QUESTION_BODY + "\n------ HẾT ------\n**BẢNG ĐÁP ÁN**\n1A 2B 3C"),
        _FakePage("Lời giải\nabc\nLời giải\nxyz"),
    ]
    assert detect_solution_boundary(doc, max_pages=20) == 2


def test_strong_header_at_page_top_skips_the_whole_page():
    """Phía trước tiêu đề chỉ có dòng "HẾT" → câu hỏi đã hết ở trang trước."""
    doc = [
        _FakePage(_QUESTION_BODY),
        _FakePage(_QUESTION_BODY),
        _FakePage("------ HẾT ------\nBẢNG ĐÁP ÁN\n1A 2B 3C 4D 5A 6B"),
    ]
    assert detect_solution_boundary(doc, max_pages=20) == 2


# ── Boundary: câu cuối vắt sang trang kế (structure signal) ──────────────────

_PHAN3_PAGE = "PHẦN III. Câu trắc nghiệm trả lời ngắn.\n" + _QUESTION_BODY
_LAST_QUESTION_TAIL = (
    "tại điểm B nằm trên đường thẳng d. Biết BC có một véc tơ chỉ phương\n"
    "u = (2; a; b), hãy tính giá trị a + 2b."
)
_SOLUTION_WITHOUT_HEADER = (
    "Câu 1. Chọn B.\nTa có x = 2 nên giá trị cần tìm bằng 4.\n"
    "Câu 2. Chọn C.\nXét hàm số trên đoạn đã cho, ta được kết quả."
)


@pytest.mark.parametrize("page3,expected", [
    # Đuôi Câu 6 + "HẾT" ở trang 3 → trang 3 là trang câu hỏi (phần trên).
    (_LAST_QUESTION_TAIL + "\n HẾT \n" + _SOLUTION_WITHOUT_HEADER, 3),
    # "HẾT" ngay đầu trang 3 → câu hỏi đã hết ở trang 2.
    ("------ HẾT ------\n" + _SOLUTION_WITHOUT_HEADER, 2),
    # Chữ "hết." thường (PyMuPDF tách dòng giữa câu văn) không phải dấu hết đề.
    ("Vòi nước chảy cho tới khi bể cạn\nhết.\n" + _SOLUTION_WITHOUT_HEADER, 2),
    # Trang lời giải KHÔNG tiêu đề, gói trong một trang rồi khép bằng "HẾT":
    # trước HẾT rất nhiều chữ, nhưng có mốc "Câu N" → không phải đuôi câu hỏi.
    (_SOLUTION_WITHOUT_HEADER + "\n------ HẾT ------", 2),
    # Các kiểu dòng HẾT khác: gạch dưới, "HẾT ĐỀ THI", text dạng tổ hợp (NFD).
    (_LAST_QUESTION_TAIL + "\n________HẾT________\n" + _SOLUTION_WITHOUT_HEADER, 3),
    (_LAST_QUESTION_TAIL + "\n--- HẾT ĐỀ THI ---\n" + _SOLUTION_WITHOUT_HEADER, 3),
    (unicodedata.normalize(
        "NFD", _LAST_QUESTION_TAIL + "\n HẾT \n" + _SOLUTION_WITHOUT_HEADER,
    ), 3),
])
def test_structure_boundary_keeps_last_question_straddling_next_page(page3, expected):
    """Signal "PHẦN III + Câu 6" coi trang sau trang chứa Câu 6 là đầu phần
    giải — sai khi Câu 6 vắt sang trang đó (đề 9f2d). Dòng "HẾT" có phần đề
    đứng trước cho biết câu cuối kết thúc giữa trang kế."""
    doc = [
        _FakePage(_QUESTION_BODY),
        _FakePage(_PHAN3_PAGE),
        _FakePage(page3),
        _FakePage(_SOLUTION_WITHOUT_HEADER),
    ]
    assert detect_solution_boundary(doc, max_pages=20) == expected


# ── Toạ độ cắt ở trang ranh giới ──────────────────────────────────────────────


@pytest.mark.parametrize("name,_total,expected_pages", REAL_EXAMS)
def test_question_range_cuts_only_the_mid_page_boundary(name, _total, expected_pages):
    doc = fitz.open(_pdf_path(name))
    try:
        question_range = detect_question_range(doc, max_pages=20)
    finally:
        doc.close()

    assert question_range.n_pages == expected_pages
    if name.startswith("9f2d"):
        # Trang 5: đuôi Câu 6 kết thúc ở y≈59, bảng đáp án (vector) bắt đầu ở
        # y≈167 → cắt ở dòng "HẾT" nằm giữa hai mốc đó.
        assert question_range.last_page_cut_y is not None
        assert 59 < question_range.last_page_cut_y < 167
    else:
        assert question_range.last_page_cut_y is None


def _page_with_lines(lines: list[tuple[float, float, str]]):
    """Trang PDF thật, ghi các dòng theo đúng thứ tự cho trước (= thứ tự text)."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for x, y, text in lines:
        page.insert_text((x, y), text, fontsize=11)
    return doc, page


def test_cut_y_is_top_of_solution_header_on_single_column_page():
    doc, page = _page_with_lines([
        (50, 80, "tail of the last question, line one of the statement"),
        (50, 100, "compute the value of a + 2b."),
        (250, 140, "ANSWER KEY"),
        (50, 170, "1.B 2.C 3.D 4.A 5.B 6.C 7.D 8.A"),
    ])
    try:
        end = _locate_question_end(page)
    finally:
        doc.close()

    assert end.has_questions
    assert end.cut_y is not None and 100 < end.cut_y < 140


def test_cut_y_refused_when_header_sits_in_right_column():
    """Đề 2 cột, tiêu đề ở cột phải: cột trái còn câu hỏi phía dưới tiêu đề
    → không được cắt ngang (trả None = lấy cả trang)."""
    left_column = [
        (50, 80 + 25 * i, f"left column question text, line number {i}")
        for i in range(25)
    ]
    doc, page = _page_with_lines(left_column + [
        (320, 300, "ANSWER KEY"),
        (320, 330, "1.B 2.C 3.D"),
    ])
    try:
        assert _locate_question_end(page) == (True, None)
    finally:
        doc.close()


def test_two_columns_with_header_at_top_of_right_column_keep_the_page():
    """Tiêu đề ở ĐỈNH cột phải: phía trên nó gần như không có chữ, nhưng cột
    trái (đứng trước trong thứ tự text) vẫn là câu hỏi → giữ cả trang, không
    được coi là "phần giải bắt đầu đầu trang"."""
    left_column = [
        (50, 80 + 25 * i, f"left column question text, line number {i}")
        for i in range(25)
    ]
    doc, page = _page_with_lines(left_column + [
        (320, 60, "ANSWER KEY"),
        (320, 90, "1.B 2.C 3.D"),
    ])
    try:
        assert _locate_question_end(page) == (True, None)
    finally:
        doc.close()


def test_footer_written_first_does_not_block_the_cut():
    """Footer ghi lên ĐẦU content stream: đứng trước tiêu đề theo thứ tự text
    mà lại nằm thấp hơn — không được nhầm là cột trái của đề 2 cột."""
    doc, page = _page_with_lines([
        (50, 825, "Exam code 101 - Page 5 of 8 - More practice exams at example.com"),
        (50, 80, "tail of the last question, line one of the statement"),
        (50, 100, "compute the value of a + 2b."),
        (250, 140, "ANSWER KEY"),
        (50, 170, "1.B 2.C 3.D 4.A 5.B 6.C 7.D 8.A"),
    ])
    try:
        end = _locate_question_end(page)
    finally:
        doc.close()

    assert end.has_questions
    assert end.cut_y is not None and 100 < end.cut_y < 140


def test_rotated_page_is_never_cut():
    """Toạ độ text là của trang chưa xoay, clip lúc render thì theo trang đã
    xoay → cắt ngang sẽ cắt nhầm dải, nên lấy cả trang."""
    doc, page = _page_with_lines([
        (50, 80, "tail of the last question, line one of the statement"),
        (250, 140, "ANSWER KEY"),
    ])
    try:
        page.set_rotation(90)
        assert _locate_question_end(page) == (True, None)
    finally:
        doc.close()


def _exam_with_boundary_page(page3_lines, running=None):
    """Trang 1–2: câu hỏi; trang 3: các dòng cho trước (đúng thứ tự text);
    trang 4: lời giải. ``running`` = (y, mẫu có ``{n}``) ghi ở trang 1–2 như
    header/footer chạy lặp (số trang đổi theo trang)."""
    doc = fitz.open()
    for n in (1, 2):
        page = doc.new_page(width=595, height=842)
        for i in range(12):
            page.insert_text(
                (50, 90 + 40 * i), f"Question {n}.{i}: compute the expression below.",
                fontsize=11,
            )
        if running:
            page.insert_text((50, running[0]), running[1].format(n=n), fontsize=9)
    page = doc.new_page(width=595, height=842)
    for x, y, text in page3_lines:
        page.insert_text((x, y), text, fontsize=11)
    doc.new_page(width=595, height=842).insert_text((50, 90), "1.B 2.C 3.D", fontsize=11)
    return doc


_FOOTER = (825, "Exam code 101 - Page {n} of 8 - More practice exams at example.com")
_HEADER = (30, "Example High School - Mock exam - Mathematics - Page {n}")


@pytest.mark.parametrize("running,on_previous_pages", [
    (_FOOTER, True),
    (_FOOTER, False),   # footer chỉ có ở trang 3: vẫn nằm trong dải footer
    (_HEADER, True),
])
def test_running_element_written_first_does_not_keep_solution_page(
    running, on_previous_pages,
):
    """Header/footer ghi lên ĐẦU content stream → text thấy >= 30 chữ đứng
    trước "ANSWER KEY" dù tiêu đề nằm sát đỉnh trang 3. Trước đây: footer làm
    cả trang lời giải bị OCR; header thì OCR một dải ảnh chỉ có header."""
    y, template = running
    doc = _exam_with_boundary_page(
        [
            (50, y, template.format(n=3)),
            (250, 60, "ANSWER KEY"),
            (50, 90, "1.B 2.C 3.D 4.A 5.B 6.C 7.D 8.A"),
        ],
        running=running if on_previous_pages else None,
    )
    try:
        # Chỉ nhìn text: nghi phần giải bắt đầu GIỮA trang 3 …
        assert detect_solution_boundary(doc, max_pages=20) == 3
        # … toạ độ cho thấy phía trên tiêu đề không có câu hỏi → bỏ cả trang.
        assert detect_question_range(doc, max_pages=20) == QuestionRange(2)
    finally:
        doc.close()


# ── Answer-key grid detection ─────────────────────────────────────────────────


def test_answer_key_grid_detected_on_scanned_exam():
    """Đề scan: trang 1–4 là ảnh (không text), trang 5+ là bảng đáp án thuần."""
    doc = fitz.open(_pdf_path("41158149ae5a40ec9e7635e4ea4eb815.pdf"))
    try:
        question_pages = [doc[i].get_text("text").strip() for i in range(4)]
        key_pages = [doc[i].get_text("text").strip() for i in range(4, 8)]

        # Trang câu hỏi là ảnh scan → không có text layer để mà nhận nhầm
        assert all(len(t) < 30 for t in question_pages)
        assert all(is_answer_key_page(t) for t in key_pages)
    finally:
        doc.close()


def test_answer_key_detector_ignores_question_and_solution_pages():
    """Không được false-positive trên trang đề bài hoặc trang lời giải."""
    for name, _total, _b in REAL_EXAMS:
        if name.startswith("4115"):
            continue  # file này chỉ gồm scan + bảng đáp án
        doc = fitz.open(_pdf_path(name))
        try:
            for i in range(len(doc)):
                text = doc[i].get_text("text").strip()
                assert not is_answer_key_page(text), f"{name} trang {i + 1} bị nhận nhầm"
        finally:
            doc.close()


def test_answer_key_detector_ignores_sparse_pages():
    """Trang gần trắng không đủ token thì không được coi là bảng đáp án."""
    assert is_answer_key_page("A B C D") is False
    assert is_answer_key_page("") is False


# ── Image extraction ──────────────────────────────────────────────────────────


def test_image_extraction_covers_all_scanned_pages():
    """Bug cũ: max_pages mặc định = 10 < MAX_EXAM_PAGES = 20 → mất hình trang cuối."""
    name = "9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"
    raw = open(_pdf_path(name), "rb").read()

    images = extract_images_from_pdf(raw, max_pages=20)
    pages_with_images = {img.page_num for img in images}

    # Phải chạm được các trang > 10 (0-indexed >= 10)
    assert any(p >= 10 for p in pages_with_images), (
        f"Không tách được hình nào sau trang 10; pages={sorted(pages_with_images)}"
    )


def test_image_extraction_default_matches_ocr_page_budget():
    """Mặc định của extractor phải bám settings.MAX_EXAM_PAGES, không hardcode."""
    from app.config import get_settings

    name = "9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"
    raw = open(_pdf_path(name), "rb").read()

    default_images = extract_images_from_pdf(raw)
    explicit_images = extract_images_from_pdf(raw, max_pages=get_settings().MAX_EXAM_PAGES)

    assert len(default_images) == len(explicit_images)


def test_vector_cluster_noise_is_filtered():
    """Nét vector của công thức (gạch phân số, ngoặc lớn) bị gộp thành một khối
    rộng gần hết trang, bao trọn chữ Câu 4 của đề Thái Bình trang 1.

    Khối đó không phải hình — nó phải bị loại, nếu không sẽ được gán cho Câu 3
    rồi gửi lên VLM như một 'đồ thị'.
    """
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    figures = extract_images_from_pdf(raw, max_pages=4)
    page1 = [f for f in figures if f.page_num == 0]

    assert page1 == [], f"Trang 1 không có hình thật nào, nhưng tách ra {len(page1)}"


def test_body_text_region_detected_by_anchor_and_options():
    """Bộ lọc phải bám mốc câu / danh sách đáp án, không phải mật độ chữ —
    bảng biến thiên vẽ vector cũng nhiều chữ nhưng là hình thật."""
    from app.ocr.image_extractor import _region_is_body_text

    doc = fitz.open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"))
    try:
        page = doc[0]
        # Vùng chứa nguyên Câu 4 + 4 đáp án
        noise_rect = fitz.Rect(41.0, 354.6, 554.4, 415.7)
        assert _region_is_body_text(page, noise_rect) is True

        # Vùng trắng ở lề dưới — không có mốc câu, không có đáp án
        empty_rect = fitz.Rect(41.0, 800.0, 200.0, 830.0)
        assert _region_is_body_text(page, empty_rect) is False
    finally:
        doc.close()


def test_extracted_images_are_valid_png():
    """Ảnh tách ra phải mở được — nếu không thì gửi lên VLM sẽ lỗi."""
    name = "03a1a1a17294463cb4667ef9b6c3b34b.pdf"
    raw = open(_pdf_path(name), "rb").read()

    images = extract_images_from_pdf(raw, max_pages=20)
    assert images, "Không tách được hình nào"
    for img in images[:5]:
        assert img.image_bytes.startswith(b"\x89PNG"), f"{img.label} không phải PNG"
        assert img.width > 0 and img.height > 0


# ── Question splitter chunking ────────────────────────────────────────────────


def _straddling_text(splitter: QuestionSplitter) -> tuple[str, str]:
    """Text dài, KHÔNG có "Phần"/[Trang] → cắt cứng; Câu 7 vắt qua điểm cắt."""
    filler = "Câu 6: " + "x" * (splitter.MAX_CHARS_PER_CHUNK - 600)
    question = "Câu 7: Cho hàm số $y = f(x)$ thoả mãn\n" + "\n".join(
        f"điều kiện thứ {i}: $f({i}) = {i * i}$" for i in range(40)
    )
    text = f"{filler}\n{question}\nCâu 8: Câu cuối.\n" + "y" * 3000
    return text, question


def test_hard_cut_really_splits_the_question():
    """Kiểm tra tiền đề của test overlap: không overlap thì Câu 7 bị cắt đôi."""
    splitter = QuestionSplitter()
    text, question = _straddling_text(splitter)
    chunks, clean = splitter._plan_chunks(text)

    assert clean is False
    assert len(chunks) >= 2
    assert not any(question in c for c in chunks)


def test_overlap_copies_the_whole_straddling_question():
    """Overlap phải chép NGUYÊN câu vắt ranh giới sang chunk sau, bắt đầu
    đúng ở mốc "Câu 7" — không phải N ký tự cuối (sinh câu cụt đầu)."""
    splitter = QuestionSplitter()
    text, question = _straddling_text(splitter)

    chunks = splitter._apply_overlap(splitter._split_into_chunks(text))

    assert question in chunks[1]
    assert chunks[1].startswith("Câu 7:")


def test_overlap_carries_page_marker_of_the_copied_question():
    """Câu chép sang chunk sau phải kèm [Trang X] để figure_pages vẫn đúng."""
    splitter = QuestionSplitter()
    prev = "[Trang 2]\nCâu 3: abc\n[Trang 3]\nCâu 4: Cho bảng biến thiên như sau"
    out = splitter._apply_overlap([prev, "[Trang 4]\n| x | 0 | 1 |\nCâu 5: xyz"])

    assert out[1].startswith("[Trang 3]\nCâu 4: Cho bảng biến thiên")


def test_overlap_skipped_when_last_question_is_too_long():
    splitter = QuestionSplitter()
    prev = "Câu 1: " + "a" * (splitter.MAX_OVERLAP_CHARS + 100)
    assert splitter._apply_overlap([prev, "Câu 2: b"]) == [prev, "Câu 2: b"]


def test_section_chunks_have_clean_boundaries():
    """Chia theo "PHẦN" đầu dòng = ranh giới sạch → không overlap."""
    splitter = QuestionSplitter()
    body = "Câu 1: " + "nội dung " * 900
    text = f"PHẦN I. Trắc nghiệm\n{body}\nPHẦN II. Đúng sai\n{body}"

    chunks, clean = splitter._plan_chunks(text)

    assert clean is True
    assert len(chunks) == 2
    assert chunks[1].startswith("PHẦN II")


def test_section_word_inside_sentence_is_not_a_section_header():
    """ "… thành phần 2 …" giữa câu không được tách thành section."""
    splitter = QuestionSplitter()
    body = "Câu 1: Chia đoạn thẳng thành phần 2 và phần 3 bằng nhau. " * 300
    chunks, clean = splitter._plan_chunks(body)

    assert clean is False


def test_apply_overlap_is_noop_for_single_chunk():
    splitter = QuestionSplitter()
    assert splitter._apply_overlap(["chỉ một chunk"]) == ["chỉ một chunk"]


def test_content_key_normalizes_whitespace_and_case():
    """Dedup phải khớp được 2 bản trích cùng câu nhưng lệch khoảng trắng."""
    key = QuestionSplitter._content_key
    assert key("Câu 1:  Tính  đạo hàm") == key("câu 1: Tính đạo hàm\n")
    assert key("") == ""


def _q(number: str, content: str, qtype: str = "mcq") -> dict:
    return {"question_number": number, "question_type": qtype, "content": content}


def test_merge_keeps_complete_copy_of_straddling_question():
    """Câu vắt ranh giới: chunk trước ra bản CỤT, chunk sau ra bản ĐỦ nhưng
    LaTeX khác đôi chút (2 lần gọi LLM) → chỉ giữ 1 bản, là bản đầy đủ."""
    splitter = QuestionSplitter()
    truncated = _q("Câu 7", "Cho hàm số $y = x^2 + 3x$. Tính đạo hàm tại")
    complete = _q("Câu 7", "Cho hàm số $y = x^{2} + 3x$. Tính đạo hàm tại điểm $x = 1$.")

    merged = splitter._merge_chunk_results([
        [_q("Câu 6", "Câu sáu."), truncated],
        [complete, _q("Câu 8", "Câu tám.")],
    ])

    assert [q["question_number"] for q in merged] == ["Câu 6", "Câu 7", "Câu 8"]
    assert merged[1] is complete


def test_merge_keeps_repeated_numbers_across_sections():
    """Số câu RESTART theo phần — Câu 1 Phần II không phải bản sao Câu 1 Phần I.

    Dedup cũ dùng key (question_type, question_number) nên các câu hợp lệ
    trùng số bị xoá.
    """
    splitter = QuestionSplitter()
    phan1 = [_q("Câu 1", "Đạo hàm của $x^2$?"), _q("Câu 12", "Tích phân của $2x$?")]
    phan2 = [_q("Câu 1", "Xét tính đúng sai của mệnh đề sau."), _q("Câu 2", "Mệnh đề b.")]
    phan3 = [_q("Câu 1", "Đạo hàm của $x^3$?")]

    merged = splitter._merge_chunk_results([phan1, phan2, phan3])

    assert len(merged) == 5


def test_merge_drops_exact_duplicates_and_keeps_empty_content():
    splitter = QuestionSplitter()
    merged = splitter._merge_chunk_results([
        [_q("Câu 1", "Nội dung A"), _q("Câu 2", "")],
        [_q("Câu 9", "nội  dung a"), _q("Câu 3", "")],
    ])

    assert [q["question_number"] for q in merged] == ["Câu 1", "Câu 2", "Câu 3"]


async def test_split_end_to_end_dedups_overlapped_question(monkeypatch):
    """Đường đi thật của split(): chia chunk → overlap → (LLM giả) → gộp."""
    splitter = QuestionSplitter()
    text, _question = _straddling_text(splitter)

    async def fake_split_chunk(chunk: str) -> list[dict]:
        # Giả lập LLM: mỗi mốc "Câu N" trong chunk thành một câu; câu cuối của
        # chunk bị cụt nếu chunk dừng giữa câu.
        import re
        parts = re.split(r"(?m)^(?=Câu \d+:)", chunk)
        return [
            _q(p.split(":", 1)[0], p.split(":", 1)[1].strip())
            for p in parts if p.startswith("Câu")
        ]

    monkeypatch.setattr(splitter, "_split_chunk", fake_split_chunk)
    merged = await splitter.split(text)

    numbers = [q["question_number"] for q in merged]
    assert numbers.count("Câu 7") == 1, numbers
    cau7 = next(q for q in merged if q["question_number"] == "Câu 7")
    assert "điều kiện thứ 39" in cau7["content"], "Giữ nhầm bản cụt của Câu 7"


# ── ocr_pdf orchestration (engine giả, không gọi API) ─────────────────────────


_GOOD_PAGE = "Câu 1: " + "nội dung đủ dài " * 20
_ERROR_PAGE = "[Lỗi OCR từ Cloud Vision API: Error code: 500 - " + "x" * 200 + "]"


class _FakeOCR(OCRStrategy):
    """Engine giả ghi lại từng lần gọi để kiểm tra luồng điều phối."""

    RETRY_BACKOFF_SECONDS = 0  # không chờ 1s/2s giữa các lần retry trong test

    def __init__(self, responses: list[str] | None = None):
        self.calls: list[tuple[int, str | None]] = []   # (kích thước ảnh, detail)
        self.images: list[bytes] = []
        self.responses = responses or []

    async def ocr_image(self, image_bytes, mime_type="image/jpeg", is_exam=False, detail=None) -> str:
        self.calls.append((len(image_bytes), detail))
        self.images.append(image_bytes)
        if self.responses:
            return self.responses.pop(0)
        return _GOOD_PAGE



async def test_ocr_pdf_only_reads_question_pages():
    """ocr_pdf phải dừng đúng ở boundary, không OCR phần lời giải."""
    raw = open(_pdf_path("9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"), "rb").read()

    engine = _FakeOCR()
    pages = await engine.ocr_pdf(raw)

    assert len(engine.calls) == 5, f"OCR {len(engine.calls)} trang, kỳ vọng 5"
    assert len(pages) == 5

    # Trang 5 chỉ gửi phần trên dòng "HẾT" (đuôi Câu 6) — VLM không được
    # thấy bảng đáp án / lời giải ở nửa dưới trang.
    full_height = fitz.Pixmap(engine.images[3]).height
    boundary_height = fitz.Pixmap(engine.images[4]).height
    assert boundary_height < full_height / 4


@pytest.mark.parametrize("header", [
    "**BẢNG ĐÁP ÁN**",
    "| BẢNG ĐÁP ÁN |",                 # VLM chép tiêu đề thành ô bảng markdown
    "\\textbf{HƯỚNG DẪN GIẢI}",        # VLM chép tiêu đề thành LaTeX
])
async def test_ocr_text_is_cut_at_solution_header(header):
    """Lưới an toàn khi VLM chép luôn tiêu đề phần giải (đề scan, trang không
    cắt ngang được): bỏ từ tiêu đề trở đi và dừng OCR. Trang 1 được miễn vì
    hay có tiêu đề bìa kiểu "… hướng dẫn giải chi tiết"."""
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    cover = "ĐỀ THI THỬ TỐT NGHIỆP THPT\nHƯỚNG DẪN GIẢI CHI TIẾT\n" + _GOOD_PAGE
    page2 = _GOOD_PAGE + f"\n\n{header}\n| 1.B | 2.C | 3.D |"
    engine = _FakeOCR(responses=[cover, page2, _GOOD_PAGE, _GOOD_PAGE])

    pages = await engine.ocr_pdf(raw)

    assert len(engine.calls) == 2, "Không dừng khi text OCR có tiêu đề phần giải"
    assert pages == [cover, _GOOD_PAGE.rstrip()]


async def test_ocr_pdf_retry_uses_original_detail():
    """Retry phải đổi ảnh mà model thấy. Tăng DPI không làm được (API thu
    mọi ảnh về cạnh 2048px) → retry gửi lại ảnh 300 DPI với detail="original"."""
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    engine = _FakeOCR(responses=["x", "x", _GOOD_PAGE] + [_GOOD_PAGE] * 10)
    await engine.ocr_pdf(raw)

    (size0, detail0), (size1, detail1), (size2, detail2) = engine.calls[:3]
    assert detail0 is None
    assert detail1 == detail2 == OCRStrategy.RETRY_DETAIL == "original"
    assert size0 == size1 == size2, "Retry không cần render lại trang"


async def test_ocr_error_string_never_becomes_page_text():
    """Chuỗi lỗi của engine dài > MIN_PAGE_CHARS → trước đây được coi là OCR
    thành công và lọt vào text đề. Giờ phải coi là thất bại và retry."""
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    engine = _FakeOCR(responses=[_ERROR_PAGE, _GOOD_PAGE] + [_GOOD_PAGE] * 10)
    pages = await engine.ocr_pdf(raw)

    assert pages[0] == _GOOD_PAGE
    assert not any(is_ocr_error(p) for p in pages)


async def test_failed_page_keeps_its_slot():
    """Trang lỗi cả 3 lần → "" nhưng VẪN giữ chỗ: người gọi đánh số "[Trang i]"
    và tính số trang render theo vị trí, bỏ chỗ thì mọi trang sau lệch số."""
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    engine = _FakeOCR(responses=[_ERROR_PAGE] * 3 + [_GOOD_PAGE] * 10)
    pages = await engine.ocr_pdf(raw)

    assert pages == ["", _GOOD_PAGE, _GOOD_PAGE, _GOOD_PAGE]


def test_join_page_texts_skips_empty_pages_without_renumbering():
    from app.ocr.ocr_strategy import join_page_texts

    joined = join_page_texts(["trang một", "", "trang ba"])

    assert joined == "[Trang 1]\ntrang một\n\n---\n\n[Trang 3]\ntrang ba"
    assert join_page_texts(["", "  "]) == ""


async def test_retry_keeps_the_longest_result():
    """Retry lỗi/ngắn hơn không được xoá mất phần chữ lần đầu đã đọc được."""
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    short_but_real = "Câu 12: Tính $\\int_0^1 x\\,dx$."
    engine = _FakeOCR(responses=[short_but_real, _ERROR_PAGE, "x"] + [_GOOD_PAGE] * 10)
    pages = await engine.ocr_pdf(raw)

    assert pages[0] == short_but_real


async def test_cloud_ocr_falls_back_when_detail_rejected(monkeypatch):
    """Nếu model/endpoint không nhận detail="original" (400), phải thử lại
    với detail mặc định thay vì trả lỗi cho cả lần retry."""
    import httpx
    import openai

    from app.ocr.ocr_strategy import CloudVisionOCR

    sent_details: list[str | None] = []

    class _Completions:
        async def create(self, **kwargs):
            image_url = kwargs["messages"][0]["content"][1]["image_url"]
            sent_details.append(image_url.get("detail"))
            if image_url.get("detail") == "original":
                request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
                raise openai.BadRequestError(
                    "invalid detail", response=httpx.Response(400, request=request), body=None,
                )

            class _Msg:
                content = _GOOD_PAGE

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    class _Client:
        def __init__(self, **_kwargs):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(openai, "AsyncOpenAI", _Client)

    text = await CloudVisionOCR().ocr_image(b"png", "image/png", is_exam=True, detail="original")

    assert text == _GOOD_PAGE
    assert sent_details == ["original", None]


async def test_ocr_pdf_stops_at_end_of_exam_marker():
    """Thẻ <END_OF_EXAM> từ VLM phải cắt luồng và bị gỡ khỏi text trả về —
    kèm mọi thứ VLM lỡ chép SAU thẻ (prompt bảo đặt thẻ ngay sau phần đề)."""
    raw = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()

    leaked_key = "\n| 1.B | 2.C | 3.D |\nCâu 1. Chọn B vì đạo hàm dương."
    engine = _FakeOCR(responses=[
        _GOOD_PAGE, _GOOD_PAGE + "<END_OF_EXAM>" + leaked_key, _GOOD_PAGE, _GOOD_PAGE,
    ])

    pages = await engine.ocr_pdf(raw)

    assert len(engine.calls) == 2, "Không dừng ngay khi gặp <END_OF_EXAM>"
    assert pages == [_GOOD_PAGE, _GOOD_PAGE.strip()]


def test_fallback_split_emits_full_schema():
    """Nhánh regex fallback phải trả đủ key mà solver đọc."""
    splitter = QuestionSplitter()
    questions = splitter._fallback_split("Câu 1: Tính $1+1$.\nCâu 2: Tính $2+2$.")

    assert len(questions) == 2
    for q in questions:
        assert set(q) >= {
            "question_number", "question_type",
            "has_figure", "figure_description", "figure_pages", "content",
        }


# ── Luồng PyMuPDF ─────────────────────────────────────────────────────────────


async def test_pdf_tasks_never_run_concurrently():
    """PyMuPDF không hỗ trợ đa luồng: dù nhiều request cùng gửi việc, mọi
    thao tác phải chạy lần lượt trên MỘT luồng riêng (không phải event loop)."""
    import asyncio
    import threading
    import time

    from app.ocr.pdf_executor import PDF_THREAD_NAME_PREFIX, run_pdf_task

    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}
    thread_names: set[str] = set()

    def work():
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        thread_names.add(threading.current_thread().name)
        time.sleep(0.02)
        with lock:
            state["active"] -= 1

    await asyncio.gather(*[run_pdf_task(work) for _ in range(8)])

    assert state["max_active"] == 1
    assert len(thread_names) == 1
    assert next(iter(thread_names)).startswith(PDF_THREAD_NAME_PREFIX)


async def test_concurrent_ocr_pdf_calls_share_the_pdf_thread():
    """Hai request ocr_pdf chạy song song vẫn cho kết quả đúng của từng file."""
    import asyncio

    raw_a = open(_pdf_path("03a1a1a17294463cb4667ef9b6c3b34b.pdf"), "rb").read()
    raw_c = open(_pdf_path("9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"), "rb").read()
    engine_a, engine_c = _FakeOCR(), _FakeOCR()

    pages_a, pages_c = await asyncio.gather(engine_a.ocr_pdf(raw_a), engine_c.ocr_pdf(raw_c))

    assert len(pages_a) == 4 and len(pages_c) == 5


# ── Solver: OCR text có sẵn ───────────────────────────────────────────────────


def test_visuals_without_page_count_stop_at_solution_boundary():
    """Khi người gọi đưa sẵn OCR text (không biết số trang), phần hình ảnh
    phải tự dò boundary — không render/trích hình/lấy mốc câu ở phần lời giải
    (phần lời giải lặp lại "Câu 1…", dễ làm lệch việc gán hình)."""
    from app.exam_solver.solver import _render_pages_and_extract_images

    raw = open(_pdf_path("9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"), "rb").read()
    visuals = _render_pages_and_extract_images(raw, None)

    # Trang 5 là trang ranh giới: có ảnh (đuôi Câu 6) nhưng chỉ phần trên.
    assert sorted(visuals.page_images) == [1, 2, 3, 4, 5]
    full_height = fitz.Pixmap(visuals.page_images[4]).height
    assert fitz.Pixmap(visuals.page_images[5]).height < full_height / 4
    # Phần dưới trang 5 là lời giải ("Câu 1:", "Câu 2:"…) và bảng đáp án vẽ
    # vector (bị nhận là "graph") — không được thành mốc câu hay hình của
    # Câu 6, nếu không solver sẽ nhận luôn bảng đáp án làm hình đề bài.
    assert visuals.anchors and all(a.page_num < 4 for a in visuals.anchors)
    assert all(f.page_num < 4 for f in visuals.extracted_images)


def test_visuals_with_ocr_page_count_also_cut_the_boundary_page():
    """Luồng thường: solver biết số trang từ ocr_pdf (5) — vẫn phải cắt trang
    ranh giới như khi tự dò."""
    from app.exam_solver.solver import _render_pages_and_extract_images

    raw = open(_pdf_path("9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"), "rb").read()
    visuals = _render_pages_and_extract_images(raw, 5)

    assert fitz.Pixmap(visuals.page_images[5]).height < fitz.Pixmap(visuals.page_images[4]).height / 4
    assert all(f.page_num < 4 for f in visuals.extracted_images)
