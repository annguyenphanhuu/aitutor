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
from abc import ABC, abstractmethod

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
    ^[\s*#\-–—•·:.\[(]*                              # trang trí đầu dòng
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


def _detect_solution_marker_page(doc, n: int) -> int | None:
    """Pass 1 — tìm trang ĐẦU TIÊN mang dấu hiệu rõ ràng của phần giải.

    Bốn dấu hiệu, xét theo từng trang (trang nào khớp trước thì thắng):

    1. Dòng tiêu đề "mạnh" ở BẤT KỲ đâu trên trang ("BẢNG ĐÁP ÁN", …).
    2. Tiêu đề thường trong _SOLUTION_CHECK_LINES dòng đầu (giữ hành vi cũ).
    3. Cụm "Lời giải" đứng riêng dòng, lặp >= _LOI_GIAI_MIN_MATCHES lần.
    4. Bảng đáp án thuần số/chữ, không tiêu đề (đề scan).

    TRANG 1 KHÔNG BAO GIỜ được xét: phần giải không thể bắt đầu trước câu hỏi
    đầu tiên, còn trang 1 lại là nơi hay có tiêu đề kiểu "Đề thi có đáp án /
    hướng dẫn giải chi tiết". Nhận trang 1 làm boundary nghĩa là OCR 0 trang.

    Returns 0-indexed page (>= 1), hoặc None nếu không trang nào khớp.
    """
    for page_num in range(_FIRST_SOLUTION_PAGE, n):
        raw = doc[page_num].get_text("text").strip()
        if len(raw) < _MIN_CHARS_FOR_SOLUTION_CHECK:
            continue

        match = _SOLUTION_HEADER_STRONG.search(raw)
        if match:
            logger.info(
                "📌 [Header-strong] Boundary tại trang %d (khớp %r)",
                page_num + 1, match.group(0).strip(),
            )
            return page_num

        non_empty = [line for line in raw.splitlines() if line.strip()]
        first_lines = "\n".join(non_empty[:_SOLUTION_CHECK_LINES])
        if _SOLUTION_HEADER.search(first_lines):
            logger.info(
                "📌 [Header] Boundary tại trang %d. Preview: %r",
                page_num + 1, first_lines[:80].replace("\n", " "),
            )
            return page_num

        n_loi_giai = len(_LOI_GIAI_LINE.findall(raw))
        if n_loi_giai >= _LOI_GIAI_MIN_MATCHES:
            logger.info(
                "📌 [Lời giải] Boundary tại trang %d (%d lần 'Lời giải' đứng riêng dòng)",
                page_num + 1, n_loi_giai,
            )
            return page_num

        if is_answer_key_page(raw):
            logger.info(
                "📌 [Answer-grid] Boundary tại trang %d (bảng đáp án thuần, không tiêu đề)",
                page_num + 1,
            )
            return page_num

    return None


def detect_solution_boundary(doc, max_pages: int) -> int:
    """Phát hiện trang bắt đầu phần GIẢI / ĐÁP ÁN bằng PyMuPDF native text.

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

    Chi phí: 0 API calls — PyMuPDF get_text() miễn phí.

    Returns
    -------
    int
        0-indexed page đầu tiên thuộc phần giải.
        Bằng min(len(doc), max_pages) nếu không tìm thấy.
    """
    n = min(len(doc), max_pages)

    # ── Pass 1: marker scan ──────────────────────────────────────────────
    marker_page = _detect_solution_marker_page(doc, n)

    # Structure scan chỉ được nhìn vùng câu hỏi, không nhìn phần giải.
    scan_limit = marker_page if marker_page is not None else n

    last_q22_page = None       # Signal 2: trang cuối thấy Câu 22
    last_phan3_q6_page = None  # Signal 3: trang cuối thấy PHẦN III + Câu 6
    in_phan3 = False           # Đang trong PHẦN III?

    # ── Pass 2: structure scan ───────────────────────────────────────────
    for page_num in range(scan_limit):
        page = doc[page_num]
        raw = page.get_text("text").strip()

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
    # Ưu tiên Signal 3 (section-based, chính xác hơn)
    if last_phan3_q6_page is not None:
        boundary = last_phan3_q6_page + 1
        if boundary < scan_limit:
            logger.info(
                "📌 [Section] PHẦN III Câu 6 tại trang %d → boundary trang %d. OCR 1→%d.",
                last_phan3_q6_page + 1, boundary + 1, boundary,
            )
            return boundary

    # Signal 2: Câu 22 (dự phòng)
    if last_q22_page is not None:
        boundary = last_q22_page + 1
        if boundary < scan_limit:
            logger.info(
                "📌 [Q-Count] Câu 22 tại trang %d → boundary trang %d. OCR 1→%d.",
                last_q22_page + 1, boundary + 1, boundary,
            )
            return boundary

    if marker_page is not None:
        return marker_page

    # Không tìm thấy signal → OCR toàn bộ (an toàn)
    logger.info(
        "📄 Không tìm thấy boundary trong %d trang → OCR toàn bộ %d trang.", n, n,
    )
    return n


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


def _count_question_pages(doc, max_pages: int) -> int:
    """Dò boundary phần giải, trả về số trang câu hỏi cần OCR."""
    total_pages = len(doc)
    solution_start = detect_solution_boundary(doc, max_pages)
    n_pages = min(solution_start, max_pages, total_pages)

    if solution_start < total_pages:
        logger.info(
            "📄 PDF: %d trang tổng | OCR trang 1–%d (câu hỏi) | "
            "Bỏ qua trang %d–%d (phần giải/đáp án)",
            total_pages, n_pages, solution_start + 1, total_pages,
        )
    elif total_pages > max_pages:
        logger.warning(
            "PDF có %d trang, giới hạn OCR %d trang (MAX_EXAM_PAGES). "
            "Không phát hiện phần giải.",
            total_pages, n_pages,
        )
    else:
        logger.info(
            "📄 PDF: %d trang, không có phần giải → OCR toàn bộ %d trang",
            total_pages, n_pages,
        )
    return n_pages


def _render_page_png(doc, page_num: int, dpi: int) -> bytes:
    return doc[page_num].get_pixmap(dpi=dpi).tobytes("png")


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

        Returns ``(text, is_end)``; ``is_end`` = VLM báo đã sang phần giải.
        """
        raw = await self.ocr_image(
            img_bytes, mime_type="image/png", is_exam=True, detail=detail,
        )
        if is_ocr_error(raw):
            logger.warning("⚠️ OCR page %d lỗi: %s", page_num + 1, raw[:200])
            return "", False
        if _END_OF_EXAM_TAG in raw:
            return raw.replace(_END_OF_EXAM_TAG, "").strip(), True
        return raw, False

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
                "🛑 VLM phát hiện phần Đáp án/Giải chi tiết tại trang %d. Dừng OCR.",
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
                    "🛑 VLM phát hiện phần Đáp án/Giải chi tiết tại trang %d. Dừng OCR.",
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
             trang bắt đầu phần GIẢI / ĐÁP ÁN → dừng trước đó.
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
            n_pages = await run_pdf_task(_count_question_pages, doc, settings.MAX_EXAM_PAGES)

            # ── Step 2: OCR each question page ───────────────────────────────
            if n_pages:
                pending = submit_pdf_task(_render_page_png, doc, 0, self.OCR_DPI)
            for page_num in range(n_pages):
                img_bytes = await pending
                pending = (
                    submit_pdf_task(_render_page_png, doc, page_num + 1, self.OCR_DPI)
                    if page_num + 1 < n_pages
                    else None
                )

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
                "CHỈ ĐƯỢC THÊM THẺ <END_OF_EXAM> NẾU BẠN CHẮC CHẮN NHÌN THẤY MỘT TIÊU ĐỀ LỚN CHUYỂN PHẦN NHƯ 'HƯỚNG DẪN GIẢI', 'ĐÁP ÁN CHI TIẾT'. "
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
