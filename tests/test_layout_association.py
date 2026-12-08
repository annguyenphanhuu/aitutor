"""Eval offline cho việc gán hình vào đúng câu hỏi.

Ground truth ở dưới được gán bằng tay: đọc nội dung từng câu trong PDF và
xác định câu nào sở hữu hình nào. Bằng chứng cho mỗi nhãn ghi ngay ở cột
``evidence`` — trích dẫn câu chữ trong đề ("xem hình bên dưới", "Tham khảo
hình vẽ"), nên nhãn kiểm chứng lại được, không phải do thuật toán tự sinh.

Không gọi API — chỉ PyMuPDF, chạy bao nhiêu lần cũng miễn phí.
"""

from __future__ import annotations

import os

import pytest

fitz = pytest.importorskip("fitz", reason="PyMuPDF chưa được cài")

from app.exam_solver.visual_context import select_question_visuals  # noqa: E402
from app.ocr.image_extractor import extract_images_from_pdf  # noqa: E402
from app.ocr.layout import (  # noqa: E402
    associate_figures_to_questions,
    extract_question_anchors,
)

EXAM_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "exams"
)

PDF_A = "03a1a1a17294463cb4667ef9b6c3b34b.pdf"   # Thái Bình — 4 trang câu hỏi
PDF_C = "9f2d1b536eaa4ab29d8d28f4dadfbb60.pdf"   # Quảng Ninh — 4 trang câu hỏi trọn (+ đuôi Câu 6 ở đầu trang 5)

# Số trang câu hỏi (đã xác nhận ở test_exam_pdf_pipeline.py)
QUESTION_PAGES = 4

# ── Ground truth ──────────────────────────────────────────────────────────────
# (pdf, page 0-indexed, y0 của hình làm tròn, key câu sở hữu, bằng chứng)
FIGURE_OWNERSHIP = [
    # ── Thái Bình ──
    (PDF_A, 1, 39,  "p1:Câu 8",
     "Câu 8 (cuối trang 1) nói 'có bảng biến thiên như sau'; bảng nằm đầu trang 2 — VẮT TRANG"),
    (PDF_A, 1, 572, "p2:Câu 1",
     "Phần II Câu 1, ý c) 'Bảng biến thiên của hàm số đã cho là'"),
    (PDF_A, 2, 39,  "p2:Câu 1",
     "Phần II Câu 1, ý d) 'Đồ thị của hàm số đã cho là'; đồ thị tràn sang đầu trang 3 — VẮT TRANG"),
    (PDF_A, 3, 383, "p4:Câu 6",
     "Câu 6 'Viên gạch men ... (xem hình bên dưới)'"),
    # ── Quảng Ninh ──
    (PDF_C, 0, 390, "p1:Câu 4",
     "Câu 4 'có đồ thị như hình vẽ bên'"),
    (PDF_C, 0, 620, "p1:Câu 6",
     "Câu 6 'Cho tứ diện ABCD ... (Tham khảo hình vẽ bên)'"),
    (PDF_C, 1, 71,  "p2:Câu 7",
     "Câu 7 'Cho hình chóp ... (Tham khảo hình vẽ)'"),
    (PDF_C, 3, 161, "p4:Câu 2",
     "Câu 2 'bảng quảng cáo hình chữ nhật ... (xem hình minh họa)'"),
    (PDF_C, 3, 602, "p4:Câu 5",
     "Câu 5 'được biểu diễn trong sơ đồ sau'"),
]

# Sai số cho phép khi khớp hình theo toạ độ y (điểm PDF)
_Y_TOLERANCE = 3.0


def _pdf_path(name: str) -> str:
    path = os.path.join(EXAM_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"Không tìm thấy PDF mẫu: {name}")
    return path


def _load(name: str):
    """Trả về (doc, figures, association)."""
    path = _pdf_path(name)
    raw = open(path, "rb").read()
    doc = fitz.open(path)
    figures = [f for f in extract_images_from_pdf(raw, max_pages=QUESTION_PAGES)]
    assoc = associate_figures_to_questions(doc, figures, QUESTION_PAGES)
    return doc, figures, assoc


def _find_figure(figures: list, page_num: int, y0: int):
    for fig in figures:
        if fig.page_num == page_num and abs(fig.bbox[1] - y0) <= _Y_TOLERANCE:
            return fig
    return None


# ── Anchor extraction ─────────────────────────────────────────────────────────


def test_anchors_found_on_digital_exams():
    for name in (PDF_A, PDF_C):
        doc = fitz.open(_pdf_path(name))
        try:
            anchors = extract_question_anchors(doc, QUESTION_PAGES)
            assert len(anchors) >= 15, f"{name}: chỉ thấy {len(anchors)} mốc câu"
            assert all(a.key.startswith("p") for a in anchors)
        finally:
            doc.close()


def test_anchor_keys_disambiguate_repeated_numbers():
    """Số câu restart theo phần — key phải kèm trang mới phân biệt được."""
    doc = fitz.open(_pdf_path(PDF_A))
    try:
        anchors = extract_question_anchors(doc, QUESTION_PAGES)
        labels = [a.label for a in anchors]
        keys = [a.key for a in anchors]
        assert labels.count("Câu 1") > 1, "Đề này phải có nhiều 'Câu 1' ở các phần khác nhau"
        assert len(set(keys)) == len(keys) or len(set(keys)) > len(set(labels))
    finally:
        doc.close()


def test_scanned_exam_yields_no_anchors_and_degrades_safely():
    """Đề scan không có text layer → không gán được, phải trả rỗng chứ không nổ."""
    name = "41158149ae5a40ec9e7635e4ea4eb815.pdf"
    raw = open(_pdf_path(name), "rb").read()
    doc = fitz.open(_pdf_path(name))
    try:
        anchors = extract_question_anchors(doc, QUESTION_PAGES)
        assert anchors == []
        figures = extract_images_from_pdf(raw, max_pages=QUESTION_PAGES)
        assert associate_figures_to_questions(doc, figures, QUESTION_PAGES) == {}
    finally:
        doc.close()


# ── Độ chính xác gán hình ─────────────────────────────────────────────────────


@pytest.mark.parametrize("name,page,y0,expected_key,evidence", FIGURE_OWNERSHIP)
def test_figure_assigned_to_correct_question(name, page, y0, expected_key, evidence):
    doc, figures, assoc = _load(name)
    try:
        fig = _find_figure(figures, page, y0)
        assert fig is not None, f"Không tách được hình tại trang {page + 1} y≈{y0}"

        owners = [key for key, figs in assoc.items() if any(f is fig for f in figs)]
        assert owners == [expected_key], (
            f"Hình trang {page + 1} y≈{y0} gán cho {owners}, kỳ vọng {expected_key}.\n"
            f"Bằng chứng nhãn: {evidence}"
        )
    finally:
        doc.close()


def test_cross_page_figures_resolve_to_previous_page_question():
    """Hai ca vắt trang phải trỏ về câu bắt đầu ở TRANG TRƯỚC."""
    doc, figures, assoc = _load(PDF_A)
    try:
        top_of_page2 = _find_figure(figures, 1, 39)
        top_of_page3 = _find_figure(figures, 2, 39)
        assert top_of_page2 is not None and top_of_page3 is not None

        owner2 = next(k for k, v in assoc.items() if any(f is top_of_page2 for f in v))
        owner3 = next(k for k, v in assoc.items() if any(f is top_of_page3 for f in v))

        assert owner2 == "p1:Câu 8", f"Hình đầu trang 2 gán cho {owner2}"
        assert owner3 == "p2:Câu 1", f"Hình đầu trang 3 gán cho {owner3}"
    finally:
        doc.close()


def test_two_questions_on_one_page_get_different_figures():
    """Ca hỏng điển hình của cách cũ: Câu 4 và Câu 6 cùng trang 1 đề Quảng Ninh."""
    doc, figures, assoc = _load(PDF_C)
    try:
        fig_c4 = _find_figure(figures, 0, 390)
        fig_c6 = _find_figure(figures, 0, 620)
        assert assoc["p1:Câu 4"] == [fig_c4]
        assert assoc["p1:Câu 6"] == [fig_c6]
        assert fig_c4 is not fig_c6
    finally:
        doc.close()


# ── So sánh với cách cũ ───────────────────────────────────────────────────────


def _old_primary_visual(figures: list, page_1indexed: int):
    """Ảnh chính mà pipeline CŨ sẽ chọn cho một câu có hình trên trang đó.

    Tái hiện đúng đường đi cũ: đưa cả trang cho select_question_visuals rồi
    lấy visuals[0] — chính là dòng ``primary_visual = visuals[0]`` trong solver.
    """
    visuals = select_question_visuals(
        figure_pages=[page_1indexed],
        page_images={page_1indexed: b"whole-page"},
        extracted_images=figures,
    )
    return visuals[0] if visuals else None


# ── Layout 2 cột (dữ liệu tổng hợp) ───────────────────────────────────────────
# Ba PDF trong repo đều là 1 cột, nên nhánh 2 cột được kiểm bằng PDF dựng sẵn.


def _two_column_doc():
    """PDF 1 trang, 2 cột, mỗi cột 2 câu.

    Toạ độ được chọn để luật ngây thơ "mốc gần nhất phía trên theo y" cho kết
    quả SAI: câu cột phải (y=150) nằm dưới câu cột trái (y=100), nên một hình
    ở CỘT TRÁI y=200 sẽ bị luật đó gán nhầm cho Câu 3 ở cột phải.
    """
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((42, 100), "Câu 1: noi dung")
    page.insert_text((42, 500), "Câu 2: noi dung")
    page.insert_text((320, 150), "Câu 3: noi dung")
    page.insert_text((320, 550), "Câu 4: noi dung")
    return doc


class _FakeFigure:
    def __init__(self, page_num, bbox):
        self.page_num = page_num
        self.bbox = bbox


def test_two_column_layout_is_detected():
    doc = _two_column_doc()
    try:
        anchors = extract_question_anchors(doc, 1)
        assert [a.label for a in anchors] == ["Câu 1", "Câu 2", "Câu 3", "Câu 4"]
        # Cột trái = 0, cột phải = 1
        assert [a.column for a in anchors] == [0, 0, 1, 1]
    finally:
        doc.close()


def test_figure_in_right_column_belongs_to_right_column_question():
    """Ca mà luật 'gần nhất phía trên' theo y đơn thuần sẽ sai:
    hình ở cột phải, y=200, nhưng câu gần nhất theo y lại ở cột trái."""
    doc = _two_column_doc()
    try:
        # Hình nằm cột phải (x 320–460), ngay dưới Câu 3 (y=100)
        figure = _FakeFigure(0, (320.0, 200.0, 460.0, 320.0))
        assoc = associate_figures_to_questions(doc, [figure], 1)

        assert assoc == {"p1:Câu 3": [figure]}, (
            f"Hình cột phải bị gán sai: {list(assoc)}"
        )
    finally:
        doc.close()


def test_figure_in_left_column_stays_in_left_column():
    """Ca phân biệt thật sự: chỉ xét y thì hình này thuộc Câu 3 (cột phải,
    y=150) vì đó là mốc gần nhất phía trên. Có xét cột mới ra Câu 1."""
    doc = _two_column_doc()
    try:
        figure = _FakeFigure(0, (50.0, 200.0, 190.0, 320.0))

        # Luật ngây thơ chỉ theo y sẽ chọn Câu 3 — chứng minh test có sức phân biệt
        anchors = extract_question_anchors(doc, 1)
        naive_owner = max(
            (a for a in anchors if a.y < 200.0), key=lambda a: a.y
        ).label
        assert naive_owner == "Câu 3"

        assoc = associate_figures_to_questions(doc, [figure], 1)
        assert assoc == {"p1:Câu 1": [figure]}
    finally:
        doc.close()


# ── Tích hợp vào solver ───────────────────────────────────────────────────────


def test_solver_maps_splitter_questions_to_their_own_figures():
    """Đường đi thật trong solver: từ output splitter → đúng hình của từng câu.

    Dùng trang 1 đề Quảng Ninh — Câu 4 và Câu 6 mỗi câu một hình, chính là ca
    mà cách cũ gán nhầm cả hai vào cùng một ảnh.
    """
    from app.exam_solver.solver import ExamSolver, _render_pages_and_extract_images

    raw = open(_pdf_path(PDF_C), "rb").read()
    visuals = _render_pages_and_extract_images(raw, QUESTION_PAGES)

    # Mô phỏng output splitter cho trang 1 (thứ tự đọc như trong đề)
    questions = [
        {"question_number": f"Câu {n}", "question_type": "mcq", "has_figure": n in (4, 6)}
        for n in range(1, 8)
    ]

    solver = ExamSolver.__new__(ExamSolver)  # bỏ qua __init__ (cần API key)
    resolved = solver._resolve_question_figures(questions, visuals)

    by_label = {q["question_number"]: figs for q, figs in zip(questions, resolved)}

    assert len(by_label["Câu 4"]) == 1
    assert len(by_label["Câu 6"]) == 1
    assert by_label["Câu 4"][0] is not by_label["Câu 6"][0]
    # Câu không có hình phải ra rỗng, không phải "cả trang"
    assert by_label["Câu 1"] == []
    assert by_label["Câu 2"] == []


def test_solver_falls_back_when_no_anchors():
    """Đề scan: không có mốc → trả None để solver dùng lại cách cũ."""
    from app.exam_solver.solver import ExamSolver, PdfVisuals

    solver = ExamSolver.__new__(ExamSolver)
    questions = [{"question_number": "Câu 1", "question_type": "mcq"}]

    assert solver._resolve_question_figures(questions, PdfVisuals()) == [None]


def test_new_association_beats_old_selection():
    """Đo tỉ lệ gán đúng của hai cách trên cùng bộ nhãn."""
    old_correct = new_correct = 0
    failures_old: list[str] = []

    for name in (PDF_A, PDF_C):
        doc, figures, assoc = _load(name)
        try:
            for item in FIGURE_OWNERSHIP:
                pdf, page, y0, expected_key, _ev = item
                if pdf != name:
                    continue
                fig = _find_figure(figures, page, y0)
                if fig is None:
                    continue

                # Cách mới
                owners = [k for k, v in assoc.items() if any(f is fig for f in v)]
                if owners == [expected_key]:
                    new_correct += 1

                # Cách cũ: cho sẵn ĐÚNG trang (đã ưu ái), xem ảnh chính có khớp không
                primary = _old_primary_visual(figures, page + 1)
                if primary is not None and primary.image_bytes == fig.image_bytes:
                    old_correct += 1
                else:
                    failures_old.append(f"{name[:8]} p{page + 1} y≈{y0} → {expected_key}")
        finally:
            doc.close()

    total = len(FIGURE_OWNERSHIP)
    print(f"\n  Cách cũ : {old_correct}/{total} đúng")
    print(f"  Cách mới: {new_correct}/{total} đúng")
    for f in failures_old:
        print(f"    cũ sai: {f}")

    assert new_correct == total, f"Cách mới chỉ đúng {new_correct}/{total}"
    assert new_correct > old_correct, "Cách mới phải tốt hơn cách cũ"


# ── Khớp câu của splitter với mốc toạ độ ──────────────────────────────────────


def _thpt_anchors(missing: set[tuple[int, int]] = frozenset()):
    """Mốc của đề THPT chuẩn: Phần I Câu 1–12 (trang 1–2), Phần II Câu 1–4
    (trang 3), Phần III Câu 1–6 (trang 4). ``missing`` = {(phần, câu)} bị mất."""
    from app.ocr.layout import QuestionAnchor

    anchors, y = [], 0.0
    for part, n_questions, page in ((1, 12, 0), (2, 4, 2), (3, 6, 3)):
        for i in range(1, n_questions + 1):
            y += 10
            if (part, i) in missing:
                continue
            anchors.append(QuestionAnchor(page_num=page, label=f"Câu {i}", number=i, x=40, y=y))
    return anchors


def _thpt_questions():
    return [
        {"question_number": f"Câu {i}", "part": part}
        for part, n in ((1, 12), (2, 4), (3, 6))
        for i in range(1, n + 1)
    ]


def test_missing_anchor_does_not_cascade_into_wrong_figures():
    """Mất MỘT mốc (text layer lỗi) không được kéo con trỏ sang phần khác.

    Bản cũ quét tới hết danh sách: Câu 5 Phần I khớp nhầm Câu 5 Phần III
    (trang 4) → câu đó nhận hình của câu khác, và mọi câu sau đều None.
    """
    from app.ocr.layout import resolve_question_anchor_keys

    questions = _thpt_questions()
    keys = resolve_question_anchor_keys(questions, _thpt_anchors(missing={(1, 5)}))

    by_pos = list(zip(questions, keys))
    # Câu thiếu mốc → None (quay về cách cũ), không phải mốc của phần khác
    assert keys[4] is None
    # Các câu còn lại của Phần I vẫn khớp đúng trang của Phần I
    for q, key in by_pos[:12]:
        if q["question_number"] != "Câu 5":
            assert key is not None and key.startswith(("p1:", "p2:")), (q, key)
    # Phần II và III không bị bỏ trống
    assert all(key is not None for _q, key in by_pos[12:])


def test_question_numbers_are_matched_by_number_not_label_text():
    from app.ocr.layout import QuestionAnchor, resolve_question_anchor_keys

    anchors = [
        QuestionAnchor(page_num=0, label="Câu 1", number=1, x=40, y=10),
        QuestionAnchor(page_num=0, label="Câu 2", number=2, x=40, y=20),
        QuestionAnchor(page_num=0, label="Câu 3", number=3, x=40, y=30),
    ]
    questions = [
        {"question_number": "Bài 1"},
        {"question_number": "Câu 02:"},
        {"question_number": "Câu 3"},
    ]
    assert resolve_question_anchor_keys(questions, anchors) == [
        "p1:Câu 1", "p1:Câu 2", "p1:Câu 3",
    ]


def test_skipped_question_still_lets_following_ones_match():
    """Splitter bỏ sót 1 câu → các câu sau vẫn khớp trong cửa sổ nhìn trước."""
    from app.ocr.layout import resolve_question_anchor_keys

    anchors = _thpt_anchors()
    questions = [q for q in _thpt_questions() if not (q["part"] == 1 and q["question_number"] == "Câu 3")]
    keys = resolve_question_anchor_keys(questions, anchors)

    assert all(k is not None for k in keys)


# ── Cột và vị trí hình ────────────────────────────────────────────────────────


def test_single_offset_anchor_does_not_make_page_two_columns():
    """Một mốc lệch phải (thụt lề, nằm trong bảng…) không được biến trang 1
    cột thành 2 cột — nếu không hình canh giữa sẽ bị xếp sang "cột phải"."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((42, 100), "Câu 1: noi dung")
    page.insert_text((42, 300), "Câu 2: noi dung")
    page.insert_text((320, 500), "Câu 3: noi dung")   # mốc lệch duy nhất
    page.insert_text((42, 700), "Câu 4: noi dung")
    try:
        anchors = extract_question_anchors(doc, 1)
        assert [a.column for a in anchors] == [0, 0, 0, 0]

        # Hình canh giữa (tâm x > giữa trang) nằm dưới Câu 2
        figure = _FakeFigure(0, (270.0, 330.0, 375.0, 430.0))
        assert associate_figures_to_questions(doc, [figure], 1) == {"p1:Câu 2": [figure]}
    finally:
        doc.close()


def test_side_figure_slightly_above_its_question_line():
    """Hình "vẽ bên" đặt bên phải đoạn chữ của câu, mép trên cao hơn dòng
    "Câu N" vài điểm → vẫn phải thuộc Câu N, không phải câu trước."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((42, 100), "Câu 1: noi dung")
    page.insert_text((42, 300), "Câu 2: Cho do thi nhu hinh ve ben")
    page.insert_text((42, 600), "Câu 3: noi dung")
    try:
        anchor_c2 = next(a for a in extract_question_anchors(doc, 1) if a.label == "Câu 2")
        figure = _FakeFigure(0, (380.0, anchor_c2.y - 6, 540.0, anchor_c2.y + 120))

        assert associate_figures_to_questions(doc, [figure], 1) == {"p1:Câu 2": [figure]}
    finally:
        doc.close()
