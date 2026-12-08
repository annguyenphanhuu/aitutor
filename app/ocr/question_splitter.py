"""
Question Splitter — Tách raw OCR text thành danh sách câu hỏi riêng lẻ.

Sử dụng LLM (GPT-5.4-mini) để hiểu cấu trúc đề thi và tách chính xác,
bao gồm cả câu hỏi con (a, b, c, d trong Đúng/Sai).

Pipeline:
  Raw OCR text (multi-page) → LLM Splitter → [Question_1, ..., Question_n]

Tại sao LLM thay vì regex?
  - Đề thi VN có format rất đa dạng (Câu 1 / Bài 1 / I. / 1.)
  - Câu Đúng/Sai có 4 mệnh đề con → cần hiểu ngữ cảnh
  - Đề có phần chung dùng cho nhiều câu → cần gộp context
  - LLM xử lý lỗi OCR tốt hơn regex
"""

from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher

from openai import AsyncOpenAI
from app.config import get_settings
from app.ocr.layout import question_number_of

logger = logging.getLogger(__name__)
settings = get_settings()

# Mốc bắt đầu câu hỏi trong text OCR: "Câu 5:", "**Câu 5.**", "Bài 3)" ở đầu dòng.
_QUESTION_START = re.compile(
    r"^[ \t*_#>]*(?:C[âa]u|B[àa]i)\s*\d{1,3}\b",
    re.IGNORECASE | re.MULTILINE,
)
_PAGE_MARKER = re.compile(r"\[Trang \d+\]")

SPLITTER_PROMPT = """\
Bạn là công cụ tách câu hỏi từ đề thi Toán 12.

INPUT: Nội dung đề thi đã OCR (có thể có lỗi OCR nhỏ).

NHIỆM VỤ: Tách thành danh sách các câu hỏi riêng lẻ.

QUY TẮC:
1. Mỗi câu hỏi PHẢI là một đơn vị HOÀN CHỈNH, tự chứa đủ thông tin để giải.
2. Giữ NGUYÊN LaTeX formatting ($...$, $$...$$, \\frac, \\sqrt, ...).
3. Giữ nguyên số thứ tự câu (Câu 1, Câu 2, ...).
4. Nếu câu hỏi Đúng/Sai có 4 mệnh đề a/b/c/d → giữ nguyên thành MỘT câu (không tách).
5. Nếu đề có phần chung (dữ kiện dùng cho nhiều câu) → gộp dữ kiện vào MỖI câu liên quan.
6. Bỏ qua phần header (tên trường, mã đề, thời gian, họ tên...).
7. Sửa lỗi OCR rõ ràng (VD: "ham so" → "hàm số") nhưng KHÔNG thay đổi nội dung toán học.
8. Nếu câu hỏi trắc nghiệm có 4 đáp án A/B/C/D → giữ nguyên thành MỘT câu.
9. Nếu một câu hỏi nằm trên 2 trang (bị cắt giữa chừng), hãy NỐI lại thành 1 câu hoàn chỉnh.

PHÁT HIỆN HÌNH VẼ:
- Nếu câu hỏi THAM CHIẾU đến hình vẽ, đồ thị, bảng biến thiên, hình minh họa
  (ví dụ: "như hình vẽ", "đồ thị bên", "bảng biến thiên sau", "hình chóp S.ABCD")
  → đặt "has_figure": true và mô tả ngắn hình đó trong "figure_description".
- Nếu câu hỏi THUẦN TEXT/CÔNG THỨC (không cần hình) → "has_figure": false.
- XÁC ĐỊNH trang nào chứa hình vẽ đó (dựa vào [Trang X] markers trong OCR text)
  → ghi vào "figure_pages" (array số trang, 1-indexed).

OUTPUT: JSON array, mỗi phần tử là một object:
[
  {
    "question_number": "Câu 1",
    "question_type": "mcq",
    "has_figure": false,
    "figure_description": null,
    "figure_pages": [],
    "content": "Nội dung câu hỏi"
  },
  {
    "question_number": "Câu 9",
    "question_type": "mcq",
    "has_figure": true,
    "figure_description": "Đồ thị hàm số bậc 4 đi qua gốc tọa độ, có 1 cực đại và 1 cực tiểu",
    "figure_pages": [2],
    "content": "Hàm số nào dưới đây có đồ thị là đường cong như hình vẽ..."
  }
]

Các giá trị question_type hợp lệ:
- "mcq": Trắc nghiệm chọn 1 đáp án (A/B/C/D)
- "true_false": Đúng/Sai (có 4 mệnh đề a/b/c/d)
- "short_answer": Trả lời ngắn (điền số, biểu thức)
- "essay": Tự luận

CHỈ TRẢ VỀ JSON ARRAY. KHÔNG giải thích, KHÔNG thêm markdown."""


class QuestionSplitter:
    """Split raw OCR text into individual questions using LLM."""

    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        # Use MINI model — this is a structured extraction task, not reasoning
        self.model = settings.LLM_MODEL_MINI

    # Max chars sent to LLM in one call — stay well under context limit
    # gpt-5.4-mini has ~128k token context but long input causes truncation in output
    MAX_CHARS_PER_CHUNK = 12_000

    # Overlap giữa 2 chunk liền kề = chép NGUYÊN câu hỏi cuối của chunk trước
    # (từ mốc "Câu N" cuối cùng tới hết chunk) sang đầu chunk sau. Nhờ vậy câu
    # vắt qua ranh giới luôn có ít nhất một bản đầy đủ — đúng cái quy tắc 9
    # trong SPLITTER_PROMPT muốn. Không chép "N ký tự cuối": cắt giữa câu sẽ
    # sinh ra ở chunk sau một "câu" cụt đầu, bị giải như một câu riêng.
    # Câu cuối dài hơn ngưỡng này thì bỏ overlap (không chép được trọn câu).
    MAX_OVERLAP_CHARS = 3_000

    # Hai bản trích của cùng một câu (từ 2 chunk) được coi là trùng nếu cùng số
    # câu và phần đầu nội dung giống nhau ít nhất ngần này.
    _SAME_QUESTION_HEAD_CHARS = 80
    _SAME_QUESTION_MIN_RATIO = 0.6

    async def split(self, raw_ocr_text: str) -> list[dict]:
        """Split OCR text into list of question dicts.

        For long exams (> MAX_CHARS_PER_CHUNK), auto-splits by exam section
        (Phần 1/2/3) or by page boundaries, processes each chunk independently,
        then merges results in order.

        Returns
        -------
        list[dict]
            Each dict has: question_number, question_type, content
        """
        if not raw_ocr_text or len(raw_ocr_text.strip()) < 20:
            logger.warning("OCR text too short to split: %d chars", len(raw_ocr_text))
            return []

        # Chunk nếu text quá dài
        if len(raw_ocr_text) > self.MAX_CHARS_PER_CHUNK:
            chunks, clean_boundaries = self._plan_chunks(raw_ocr_text)
            # Chia theo "Phần" thì ranh giới chunk trùng ranh giới câu → không
            # cần overlap. Chia theo trang / cắt cứng thì câu có thể vắt qua.
            if not clean_boundaries:
                chunks = self._apply_overlap(chunks)
            logger.info(
                "📄 OCR text dài (%d chars) → chia %d chunks (overlap=%s) để split",
                len(raw_ocr_text), len(chunks), not clean_boundaries,
            )
            # Process chunks song song
            import asyncio
            chunk_results = await asyncio.gather(
                *[self._split_chunk(chunk) for chunk in chunks]
            )
            merged = self._merge_chunk_results(chunk_results)
            logger.info("📋 Merged: %d unique questions from %d chunks", len(merged), len(chunks))
            return merged

        return await self._split_chunk(raw_ocr_text)

    def _merge_chunk_results(self, chunk_results: list[list[dict]]) -> list[dict]:
        """Gộp kết quả các chunk theo thứ tự, bỏ bản trùng.

        Hai loại trùng:

        1. **Câu vắt ranh giới** (do overlap): câu CUỐI của chunk trước và câu
           ĐẦU của chunk sau là cùng một câu. Hai lần gọi LLM hiếm khi trả về
           nội dung giống nhau từng ký tự (``x^2`` vs ``x^{2}``…), nên so bằng
           số câu + độ giống phần đầu, rồi giữ bản DÀI hơn — bản ở chunk trước
           thường bị cụt đuôi.
        2. **Trùng nội dung y hệt** ở bất kỳ đâu (sau khi chuẩn hoá khoảng trắng).

        KHÔNG dedup theo (question_type, question_number): số thứ tự câu
        RESTART ở mỗi phần của đề THPT (Phần I: Câu 1–12, Phần II: Câu 1–4,
        Phần III: Câu 1–6) và lặp lại lần nữa ở đề 2 mã — key đó âm thầm xoá
        các câu hợp lệ.
        """
        merged: list[dict] = []
        seen: set[str] = set()

        for chunk_qs in chunk_results:
            chunk_qs = list(chunk_qs)

            if merged and chunk_qs and self._is_same_question(merged[-1], chunk_qs[0]):
                first = chunk_qs.pop(0)
                if len(first.get("content") or "") > len(merged[-1].get("content") or ""):
                    merged[-1] = first
                    key = self._content_key(first.get("content", ""))
                    if key:
                        seen.add(key)

            for q in chunk_qs:
                key = self._content_key(q.get("content", ""))
                if key:
                    if key in seen:
                        continue
                    seen.add(key)
                # Câu rỗng nội dung vẫn giữ — không có gì để so trùng.
                merged.append(q)

        return merged

    @classmethod
    def _is_same_question(cls, a: dict, b: dict) -> bool:
        """Hai bản trích (từ 2 chunk liền kề) có phải cùng một câu không?"""
        num_a = question_number_of(a.get("question_number"))
        if num_a is None or num_a != question_number_of(b.get("question_number")):
            return False

        content_a = cls._content_key(a.get("content", ""))
        content_b = cls._content_key(b.get("content", ""))
        if not content_a or not content_b:
            return False

        head = min(len(content_a), len(content_b), cls._SAME_QUESTION_HEAD_CHARS)
        ratio = SequenceMatcher(None, content_a[:head], content_b[:head]).ratio()
        return ratio >= cls._SAME_QUESTION_MIN_RATIO

    @staticmethod
    def _content_key(content: str) -> str:
        """Khoá dedup: nội dung câu hỏi đã chuẩn hoá khoảng trắng + lowercase."""
        return re.sub(r"\s+", " ", content or "").strip().lower()

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Chép nguyên câu hỏi cuối của mỗi chunk sang đầu chunk kế tiếp.

        Kèm theo marker ``[Trang X]`` gần nhất phía trước câu đó, để LLM ở
        chunk sau vẫn ghi đúng ``figure_pages`` cho câu vắt trang.
        """
        if len(chunks) < 2:
            return chunks

        overlapped = [chunks[0]]
        for prev, cur in zip(chunks, chunks[1:]):
            tail = self._last_question_tail(prev)
            overlapped.append(f"{tail}\n{cur}" if tail else cur)
        return overlapped

    def _last_question_tail(self, chunk: str) -> str:
        """Đoạn từ mốc câu hỏi cuối cùng tới hết chunk ("" nếu không dùng được)."""
        starts = [m.start() for m in _QUESTION_START.finditer(chunk)]
        if not starts:
            return ""

        tail = chunk[starts[-1]:].strip()
        if len(tail) > self.MAX_OVERLAP_CHARS:
            return ""

        page_markers = _PAGE_MARKER.findall(chunk[: starts[-1]])
        if page_markers:
            tail = f"{page_markers[-1]}\n{tail}"
        return tail

    def _split_into_chunks(self, text: str) -> list[str]:
        """Chia text thành các chunk ≤ MAX_CHARS_PER_CHUNK (xem ``_plan_chunks``)."""
        return self._plan_chunks(text)[0]

    def _plan_chunks(self, text: str) -> tuple[list[str], bool]:
        """Chia text theo section markers (Phần 1/2/3) hoặc page boundaries.

        Ưu tiên:
          1. Tách theo "Phần 1", "Phần 2", "Phần 3" (cấu trúc đề THPT QG)
          2. Nếu không có → tách theo [Trang X] markers
          3. Nếu vẫn không → tách theo MAX_CHARS_PER_CHUNK cứng

        Returns
        -------
        (chunks, clean_boundaries)
            ``clean_boundaries`` = True khi chia theo "Phần": ranh giới chunk
            trùng ranh giới câu hỏi nên không cần overlap.
        """
        # Thử tách theo section markers. Chỉ nhận "Phần N" ĐẦU DÒNG: cụm
        # "phần 2" giữa câu chữ ("…chia thành phần 2 …") mà bị coi là tiêu đề
        # thì ranh giới chunk rơi vào giữa câu hỏi, trong khi nhánh này được
        # tin là ranh giới sạch (không overlap).
        section_pattern = re.compile(
            r"(?=^[ \t*#_>]*(?:PHẦN|Phần|phần)\s+(?:[IVX]+|\d+)[\s\.\:\—\-])",
            re.IGNORECASE | re.MULTILINE,
        )
        sections = section_pattern.split(text)
        sections = [s.strip() for s in sections if s.strip()]

        if len(sections) >= 2:
            # Merge sections nhỏ vào nhau nếu cần
            chunks = []
            current = ""
            for sec in sections:
                if len(current) + len(sec) <= self.MAX_CHARS_PER_CHUNK:
                    current += "\n\n" + sec if current else sec
                else:
                    if current:
                        chunks.append(current)
                    current = sec
            if current:
                chunks.append(current)
            if chunks:
                return chunks, True

        # Thử tách theo [Trang X] markers
        page_pattern = re.compile(r"(?=\[Trang \d+\])")
        pages = page_pattern.split(text)
        pages = [p.strip() for p in pages if p.strip()]

        if len(pages) >= 2:
            chunks = []
            current = ""
            for page in pages:
                if len(current) + len(page) <= self.MAX_CHARS_PER_CHUNK:
                    current += "\n\n" + page if current else page
                else:
                    if current:
                        chunks.append(current)
                    current = page
            if current:
                chunks.append(current)
            if chunks:
                return chunks, False

        # Fallback: tách cứng theo MAX_CHARS_PER_CHUNK (tìm điểm ngắt tại dòng mới)
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.MAX_CHARS_PER_CHUNK
            if end < len(text):
                # Tìm điểm ngắt gần nhất (dòng mới)
                newline_pos = text.rfind("\n", start, end)
                if newline_pos > start:
                    end = newline_pos
            chunks.append(text[start:end].strip())
            start = end
        return [c for c in chunks if c], False

    async def _split_chunk(self, chunk_text: str) -> list[dict]:
        """Gọi LLM để split một chunk text. Internal helper."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": SPLITTER_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": f"Nội dung đề thi:\n\n{chunk_text}",
                    },
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "exam_questions",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "questions": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "question_number": {"type": "string"},
                                            "question_type": {
                                                "type": "string",
                                                "enum": ["mcq", "true_false", "short_answer", "essay"],
                                            },
                                            "has_figure": {"type": "boolean"},
                                            "figure_description": {"type": ["string", "null"]},
                                            "figure_pages": {
                                                "type": "array",
                                                "items": {"type": "integer"},
                                            },
                                            "content": {"type": "string"},
                                        },
                                        "required": [
                                            "question_number", "question_type",
                                            "has_figure", "figure_description",
                                            "figure_pages", "content",
                                        ],
                                        "additionalProperties": False,
                                    },
                                },
                            },
                            "required": ["questions"],
                            "additionalProperties": False,
                        },
                    },
                },
                temperature=0.0,
            )

            content = response.choices[0].message.content.strip()

            # Cost tracking
            from app.utils.cost_tracker import log_call
            usage = response.usage
            input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
            output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
            log_call(
                agent="QuestionSplitter",
                model=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

            parsed = json.loads(content)
            questions = parsed.get("questions", [])

            if not isinstance(questions, list):
                logger.error("Splitter returned non-list: %s", type(questions))
                return []

            # Validate structure
            validated = []
            for q in questions:
                if isinstance(q, dict) and "content" in q:
                    validated.append({
                        "question_number": q.get("question_number", f"Câu {len(validated) + 1}"),
                        "question_type": q.get("question_type", "mcq"),
                        "has_figure": q.get("has_figure", False),
                        "figure_description": q.get("figure_description"),
                        "figure_pages": q.get("figure_pages", []),
                        "content": q["content"],
                    })

            return validated

        except json.JSONDecodeError as e:
            logger.error("Splitter JSON parse error: %s", e)
            return self._fallback_split(chunk_text)
        except Exception as e:
            logger.error("Splitter error: %s", e)
            return self._fallback_split(chunk_text)


    def _fallback_split(self, text: str) -> list[dict]:
        """Regex-based fallback if LLM splitting fails."""
        import re

        # Try common Vietnamese exam patterns
        pattern = r"(?:Câu|Bài)\s+(\d+)[.:\s]"
        splits = re.split(pattern, text, flags=re.IGNORECASE)

        questions = []
        i = 1
        while i < len(splits) - 1:
            num = splits[i]
            content = splits[i + 1].strip()
            if content:
                questions.append({
                    "question_number": f"Câu {num}",
                    "question_type": "mcq",
                    "has_figure": False,
                    "figure_description": None,
                    "figure_pages": [],
                    "content": content,
                })
            i += 2

        if not questions and text.strip():
            # Last resort: treat entire text as one question
            questions = [{
                "question_number": "Câu 1",
                "question_type": "essay",
                "has_figure": False,
                "figure_description": None,
                "figure_pages": [],
                "content": text.strip(),
            }]

        logger.warning(
            "⚠️ Used fallback regex splitter: %d questions", len(questions)
        )
        return questions
