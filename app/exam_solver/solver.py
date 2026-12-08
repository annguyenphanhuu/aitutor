"""
ExamSolver — End-to-end exam solving pipeline.

Pipeline:
  1. Upload → OCR (Cloud VLM or Local GOT-OCR2.0)
  2. Question Splitting (LLM)
  3. Per-Question Solving (semi-parallel, Semaphore=5):
     - Classify skill (reuse Orchestrator logic)
     - GraphRAG retrieval (per question — ensures accurate context)
     - Teacher Agent (answer mode — direct solution)
  4. Aggregation → formatted Markdown + LaTeX report

KEY DESIGN DECISIONS:
  • Dual OCR Engine (Strategy Pattern): swap cloud/local without pipeline change
  • Per-Question Solving: each question gets its own RAG retrieval → accurate context
  • Semi-Parallel (Semaphore): 5x faster than sequential, same accuracy
  • asyncio.gather() preserves question order in output
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.ocr.ocr_strategy import get_ocr_engine, join_page_texts
from app.ocr.pdf_executor import run_pdf_task
from app.ocr.question_splitter import QuestionSplitter
from app.agents.teacher_agent import TeacherAgent
from app.knowledge_tracing.service import get_all_masteries
from app.knowledge_tracing.skill_graph import SKILLS
from app.exam_solver.visual_context import select_question_visuals

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class QuestionSolution:
    """Solution for a single exam question."""
    question_number: str
    question_type: str
    content: str          # original question text
    skill_id: Optional[str] = None
    skill_name: Optional[str] = None
    solution: str = ""
    error: Optional[str] = None


@dataclass
class ExamSolverResult:
    """Aggregated result from the exam solver pipeline."""
    total_questions: int = 0
    solutions: list[QuestionSolution] = field(default_factory=list)
    report_markdown: str = ""
    skill_stats: dict = field(default_factory=dict)
    raw_ocr: str = ""
    ocr_engine_used: str = "cloud"
    elapsed_seconds: float = 0.0
    extracted_images: list = field(default_factory=list)  # ExtractedImage objects


# Type for progress callback: (current, total, question_number) → None
ProgressCallback = Callable[[int, int, str], None]

# DPI dùng khi render trang PDF làm ảnh cho Vision — cân bằng chất lượng/token cost
PAGE_RENDER_DPI = 200


@dataclass
class PdfVisuals:
    """Toàn bộ dữ liệu hình ảnh trích từ một PDF đề thi."""

    page_images: dict[int, bytes] = field(default_factory=dict)   # 1-indexed → PNG
    extracted_images: list = field(default_factory=list)          # ExtractedImage
    anchors: list = field(default_factory=list)                   # QuestionAnchor
    figures_by_question: dict = field(default_factory=dict)       # anchor.key → [figure]


def _in_solution_part(page_num: int, y: float, n_pages: int, cut_y: float | None) -> bool:
    """Điểm (trang 0-indexed, toạ độ y) nằm ở phần giải của trang ranh giới?"""
    return cut_y is not None and page_num == n_pages - 1 and y >= cut_y


def _render_pages_and_extract_images(pdf_bytes: bytes, n_pages: int | None) -> PdfVisuals:
    """Render ảnh từng trang, tách hình rời, và gán hình vào đúng câu hỏi.

    Đây là hàm ĐỒNG BỘ và nặng CPU (PyMuPDF rasterize). Luôn gọi qua
    ``run_pdf_task`` — chạy thẳng trong event loop sẽ treo toàn bộ server
    (đo được ~1.6s cho một đề scan 8 trang), còn ``asyncio.to_thread`` có thể
    chạy MuPDF song song trên nhiều luồng (không được hỗ trợ).

    Parameters
    ----------
    n_pages :
        Số trang câu hỏi. ``None`` = chưa biết (người gọi đưa sẵn OCR text)
        → tự dò boundary phần giải, để không render/trích hình/lấy mốc câu
        của phần lời giải.
    """
    visuals = PdfVisuals()

    try:
        import fitz
    except ImportError:
        logger.warning("⚠️ PyMuPDF chưa được cài — bỏ qua phần hình ảnh")
        return visuals

    doc = None
    # Trang câu hỏi cuối có thể chỉ có câu hỏi ở phần trên — nửa dưới là bảng
    # đáp án / lời giải. cut_y = nơi phần câu hỏi kết thúc trên trang đó.
    cut_y: float | None = None
    try:
        from app.ocr.ocr_strategy import detect_question_range, render_page_png

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        # Luôn dò lại (miễn phí, chỉ đọc text layer): ngoài số trang còn cần
        # chỗ cắt ở trang ranh giới, thứ mà danh sách text OCR không mang theo.
        question_range = detect_question_range(doc, settings.MAX_EXAM_PAGES)
        if n_pages is None:
            n_pages = question_range.n_pages
        # Chỉ cắt khi trang cuối đang xét ĐÚNG là trang ranh giới — OCR có thể
        # đã dừng sớm hơn nhờ <END_OF_EXAM>.
        if n_pages == question_range.n_pages:
            cut_y = question_range.last_page_cut_y

        n_render_pages = min(len(doc), n_pages)
        for pg_num in range(n_render_pages):
            clip_bottom = cut_y if pg_num == n_pages - 1 else None
            visuals.page_images[pg_num + 1] = render_page_png(
                doc, pg_num, PAGE_RENDER_DPI, clip_bottom,
            )
        logger.info("📸 Rendered %d page images for Vision", len(visuals.page_images))
    except Exception as e:
        logger.warning("⚠️ Page image rendering failed: %s", e)

    if n_pages is None:
        # Dò boundary thất bại ở trên → dùng trần của pipeline.
        n_pages = settings.MAX_EXAM_PAGES

    try:
        from app.ocr.image_extractor import extract_images_from_pdf

        # max_pages phải khớp số trang OCR, nếu không hình ở trang cuối bị mất.
        images = extract_images_from_pdf(pdf_bytes, max_pages=n_pages)
        # Hình nằm dưới chỗ cắt là của phần giải (bảng đáp án vẽ bằng vector
        # được nhận là "graph") — không được gán làm hình của câu cuối.
        visuals.extracted_images = [
            img for img in images
            if not _in_solution_part(img.page_num, img.bbox[1], n_pages, cut_y)
        ]
        logger.info("📸 Extracted %d standalone images from PDF", len(visuals.extracted_images))
    except Exception as e:
        logger.warning("⚠️ Image extraction failed: %s", e)

    # Gán hình vào câu hỏi bằng toạ độ. Thất bại ở đây không được làm hỏng
    # pipeline — solver sẽ tự quay về cách chọn theo trang.
    if doc is not None:
        try:
            from app.ocr.layout import (
                associate_figures_to_questions,
                extract_question_anchors,
            )

            # Phần lời giải lặp lại "Câu 1:", "Câu 2:"… — bỏ mốc dưới chỗ cắt.
            visuals.anchors = [
                anchor for anchor in extract_question_anchors(doc, n_pages)
                if not _in_solution_part(anchor.page_num, anchor.y, n_pages, cut_y)
            ]
            visuals.figures_by_question = associate_figures_to_questions(
                doc, visuals.extracted_images, n_pages, anchors=visuals.anchors,
            )
        except Exception as e:
            logger.warning("⚠️ Layout association failed: %s", e)
        finally:
            doc.close()

    return visuals


class ExamSolver:
    """Orchestrates the full exam solving pipeline.

    Parameters
    ----------
    ocr_engine : str
        "cloud" → GPT-4o-mini Vision | "local" → GOT-OCR2.0
    """

    def __init__(self, ocr_engine: str | None = None):
        self.ocr_engine_name = ocr_engine or settings.OCR_ENGINE
        self.ocr = get_ocr_engine(self.ocr_engine_name)
        self.splitter = QuestionSplitter()
        self.teacher = TeacherAgent(model=settings.EXAM_SOLVER_MODEL)
        self._semaphore = asyncio.Semaphore(settings.SOLVE_CONCURRENCY)

        # Classifier — reuse Orchestrator's OpenAI client
        from openai import AsyncOpenAI
        self._classifier_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def solve(
        self,
        file_bytes: bytes,
        file_type: str,       # "image" | "pdf"
        mime_type: str,
        user_id: int,
        db: AsyncSession,
        on_progress: Optional[ProgressCallback] = None,
        raw_ocr_text: Optional[str] = None,
    ) -> ExamSolverResult:
        """Full pipeline: OCR → Split → Solve each → Aggregate.

        Parameters
        ----------
        file_bytes : bytes
            Raw file content (image or PDF).
        file_type : str
            "image" or "pdf".
        mime_type : str
            MIME type of the uploaded file.
        user_id : int
            Current user ID for mastery lookup.
        db : AsyncSession
            Database session.
        on_progress : callable, optional
            Async callback (current, total, question_number) for SSE updates.
        raw_ocr_text : str, optional
            If provided, skips the OCR step and uses this text directly.

        Returns
        -------
        ExamSolverResult
        """
        t0 = time.monotonic()

        # ── Step 1: OCR ─────────────────────────────────────────
        if raw_ocr_text:
            logger.info("🔍 Exam Solver: Using provided OCR text (engine=%s, type=%s)", self.ocr_engine_name, file_type)
            raw_ocr = raw_ocr_text
        else:
            logger.info("🔍 Exam Solver: OCR start (engine=%s, type=%s)", self.ocr_engine_name, file_type)

        extracted_images = []
        page_images: dict[int, bytes] = {}  # page_num (1-indexed) → PNG bytes
        visuals = PdfVisuals()

        if file_type == "pdf":
            if not raw_ocr_text:
                page_texts = await self.ocr.ocr_pdf(file_bytes)
                raw_ocr = join_page_texts(page_texts)
                n_ocr_pages = len(page_texts)  # kể cả trang rỗng — giữ đúng số trang
            else:
                # OCR text có sẵn → không biết đã quét bao nhiêu trang.
                # None = để bước dưới tự dò boundary phần giải (miễn phí).
                n_ocr_pages = None

            # Step 1b+1c: Render page images + extract figures + gán hình vào câu.
            # PyMuPDF là CPU-bound và không thread-safe → luồng PyMuPDF riêng.
            visuals = await run_pdf_task(
                _render_pages_and_extract_images, file_bytes, n_ocr_pages,
            )
            page_images = visuals.page_images
            extracted_images = visuals.extracted_images
        else:
            if not raw_ocr_text:
                raw_ocr = await self.ocr.ocr_image(file_bytes, mime_type)
            # For single images, store as page 1
            page_images[1] = file_bytes

        logger.info("📄 OCR done: %d chars", len(raw_ocr))

        # ── Step 2: Split questions ──────────────────────────────
        questions = await self.splitter.split(raw_ocr)
        total = len(questions)
        n_with_fig = sum(1 for q in questions if q.get("has_figure"))
        logger.info("📋 Split done: %d questions (%d with figures)", total, n_with_fig)

        if total == 0:
            return ExamSolverResult(
                raw_ocr=raw_ocr,
                ocr_engine_used=self.ocr_engine_name,
                report_markdown="⚠️ Không tách được câu hỏi nào từ đề thi. Hãy kiểm tra lại file.",
                elapsed_seconds=time.monotonic() - t0,
            )

        # ── Step 2b: Gán hình cho từng câu bằng toạ độ ───────────
        # Trả về list song song với `questions`; phần tử None nghĩa là không
        # khớp được mốc nào → câu đó dùng lại cách chọn hình theo trang.
        question_figures = self._resolve_question_figures(questions, visuals)

        # ── Step 3: Solve semi-parallel (Semaphore) ──────────────
        # Each question is fully independent → safe to parallelize
        masteries = await get_all_masteries(db, user_id)
        progress_counter = {"done": 0}

        async def _solve_with_semaphore(q: dict, figures: list | None) -> QuestionSolution:
            async with self._semaphore:
                result = await self._solve_single(
                    q,
                    masteries,
                    page_images,
                    extracted_images,
                    question_figures=figures,
                )
                progress_counter["done"] += 1
                if on_progress:
                    on_progress(
                        progress_counter["done"],
                        total,
                        q["question_number"],
                    )
                return result

        solutions: list[QuestionSolution] = list(
            await asyncio.gather(
                *[
                    _solve_with_semaphore(q, figs)
                    for q, figs in zip(questions, question_figures)
                ]
            )
        )

        elapsed = time.monotonic() - t0
        logger.info(
            "✅ Exam Solver done: %d questions in %.1fs (engine=%s)",
            total, elapsed, self.ocr_engine_name,
        )

        # ── Step 4: Aggregate ────────────────────────────────────
        return self._aggregate(solutions, raw_ocr, elapsed, extracted_images)

    def _resolve_question_figures(
        self,
        questions: list[dict],
        visuals: PdfVisuals,
    ) -> list[list | None]:
        """Trả về, cho mỗi câu, danh sách hình của riêng nó (hoặc None).

        None nghĩa là không xác định được bằng toạ độ — người gọi phải quay về
        cách cũ (chọn hình theo trang). Đề scan luôn rơi vào nhánh này vì không
        có text layer để lấy mốc câu.
        """
        if not visuals.anchors or not visuals.figures_by_question:
            return [None] * len(questions)

        try:
            from app.ocr.layout import resolve_question_anchor_keys

            keys = resolve_question_anchor_keys(questions, visuals.anchors)
        except Exception as e:
            logger.warning("⚠️ Không khớp được câu với mốc toạ độ: %s", e)
            return [None] * len(questions)

        resolved: list[list | None] = []
        n_located = 0
        for key in keys:
            if key is None:
                resolved.append(None)
                continue
            figures = visuals.figures_by_question.get(key)
            if figures:
                n_located += 1
            # Khớp được mốc nhưng mốc đó không có hình → [] (chắc chắn không
            # có hình), khác hẳn None (không biết).
            resolved.append(figures or [])

        logger.info("📐 %d câu được gán hình theo toạ độ", n_located)
        return resolved

    async def _solve_single(
        self,
        question: dict,
        masteries: dict[str, float],
        page_images: dict[int, bytes] | None = None,
        extracted_images: list | None = None,
        question_figures: list | None = None,
    ) -> QuestionSolution:
        """Solve a single question: classify → RAG → Teacher.

        If the question has_figure and page images are available,
        uses Vision model (respond_with_image) for accurate visual reasoning.
        Otherwise uses text-only model (respond) which is cheaper.
        """
        content = question["content"]
        q_num = question["question_number"]
        has_figure = question.get("has_figure", False)
        figure_pages = question.get("figure_pages", [])

        try:
            # Classify skill
            classification = await self._classify_question(content)
            skill_id = classification.get("skill_id")
            skill_ids = classification.get("skill_ids", [])
            formula_ids = classification.get("formula_ids", [])

            if not skill_ids and skill_id:
                skill_ids = [skill_id]
            if not skill_id and skill_ids:
                skill_id = skill_ids[0]

            # Route: Vision (has_figure) or Text-only
            if has_figure and page_images:
                if question_figures:
                    # Hình đã được gán bằng toạ độ → chỉ đưa đúng hình của câu
                    # này, không để select_question_visuals chọn theo diện tích.
                    visuals = select_question_visuals(
                        figure_pages=sorted({f.page_num + 1 for f in question_figures}),
                        page_images=page_images,
                        extracted_images=question_figures,
                    )
                else:
                    # None = không xác định được bằng toạ độ → cách cũ.
                    # [] = đã xác định là câu này không có hình → vẫn cho fallback
                    #      ảnh nguyên trang vì splitter tin là có hình.
                    visuals = select_question_visuals(
                        figure_pages=figure_pages,
                        page_images=page_images,
                        extracted_images=extracted_images if question_figures is None else [],
                    )

                if visuals:
                    primary_visual = visuals[0]
                    logger.info(
                        "🖼️ %s: Vision solve (%d focused visual(s), pages=%s, labels=%s)",
                        q_num,
                        len(visuals),
                        sorted({visual.page_num for visual in visuals}),
                        [visual.label for visual in visuals],
                    )
                    response = await self.teacher.respond_with_image(
                        image_bytes=primary_visual.image_bytes,
                        image_mime=primary_visual.mime_type,
                        ocr_text=content,
                        user_text=(
                            f"Giải {q_num}. Chỉ giải câu này, không giải câu khác. "
                            f"Mô tả hình từ bước tách đề: "
                            f"{question.get('figure_description') or 'không có'}."
                        ),
                        mode="answer",
                        mastery_level="proficient",
                        skill_id=skill_id,
                        skill_ids=skill_ids,
                        formula_ids=formula_ids,
                        masteries=masteries,
                        p_mastery=masteries.get(skill_id, 0.5) if skill_id else 0.5,
                        question_type=question["question_type"],
                        image_label=primary_visual.label,
                        additional_images=[
                            (visual.image_bytes, visual.mime_type, visual.label)
                            for visual in visuals[1:]
                        ],
                    )
                else:
                    # No image available, fallback to text
                    response = await self.teacher.respond(
                        question=content,
                        mode="answer",
                        mastery_level="proficient",
                        skill_id=skill_id,
                        skill_ids=skill_ids,
                        formula_ids=formula_ids,
                        masteries=masteries,
                        p_mastery=masteries.get(skill_id, 0.5) if skill_id else 0.5,
                        question_type=question["question_type"],
                    )
            else:
                # Text-only solve (cheaper, faster)
                response = await self.teacher.respond(
                    question=content,
                    mode="answer",
                    mastery_level="proficient",
                    skill_id=skill_id,
                    skill_ids=skill_ids,
                    formula_ids=formula_ids,
                    masteries=masteries,
                    p_mastery=masteries.get(skill_id, 0.5) if skill_id else 0.5,
                    question_type=question["question_type"],
                )

            skill_info = SKILLS.get(skill_id, {}) if skill_id else {}
            return QuestionSolution(
                question_number=q_num,
                question_type=question["question_type"],
                content=content,
                skill_id=skill_id,
                skill_name=skill_info.get("name"),
                solution=response,
            )

        except Exception as e:
            logger.error("❌ Failed to solve %s: %s", q_num, e)
            return QuestionSolution(
                question_number=q_num,
                question_type=question["question_type"],
                content=content,
                solution=f"⚠️ Không thể giải câu này. Lỗi: {str(e)}",
                error=str(e),
            )

    async def _classify_question(self, content: str) -> dict:
        """Lightweight classification — extract skill_id for RAG routing."""
        from app.knowledge_tracing.skill_graph import SKILLS as _SKILLS
        from app.rag.formula_registry import list_formulas

        skills_list = "\n".join(
            f"- {k}: {v['name']} ({v['chapter']})" for k, v in _SKILLS.items()
        )
        try:
            formulas_list = "\n".join(
                f"- {f['id']}: {f.get('metadata', {}).get('chapter', '')}"
                for f in list_formulas()
            )
        except Exception:
            formulas_list = ""

        prompt = f"""Phân loại câu hỏi Toán 12 sau. Xác định skill_id chính và formula_ids liên quan.

Danh sách skill_id:
{skills_list}

Danh sách formula_id:
{formulas_list}

Trả về JSON:
{{"skill_id": "skill_id_chinh_hoac_null", "skill_ids": ["skill_id_1"], "formula_ids": ["formula_id_1"]}}

CHỈ TRẢ VỀ JSON."""

        try:
            response = await self._classifier_client.responses.create(
                model=settings.LLM_MODEL_MINI,
                input=[
                    {"role": "user", "content": f"{prompt}\n\nCâu hỏi: {content[:1500]}"},
                ],
            )

            text = response.output_text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                text = text.rsplit("```", 1)[0]
            result = json.loads(text)

            # Cost tracking
            from app.utils.cost_tracker import log_call
            input_tokens = getattr(response.usage, "input_tokens", 0) if response.usage else 0
            output_tokens = getattr(response.usage, "output_tokens", 0) if response.usage else 0
            log_call(
                agent="ExamSolver.Classifier",
                model=settings.LLM_MODEL_MINI,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

            return result
        except Exception:
            return {"skill_id": None, "skill_ids": [], "formula_ids": []}

    def _aggregate(
        self,
        solutions: list[QuestionSolution],
        raw_ocr: str,
        elapsed: float,
        extracted_images: list | None = None,
    ) -> ExamSolverResult:
        """Aggregate per-question solutions into a formatted report."""

        # Skill statistics
        skill_stats: dict[str, int] = {}
        for s in solutions:
            if s.skill_id:
                skill_stats[s.skill_id] = skill_stats.get(s.skill_id, 0) + 1

        # Build Markdown report
        parts: list[str] = []
        for s in solutions:
            skill_label = f" `[{s.skill_name}]`" if s.skill_name else ""
            section = f"### {s.question_number}{skill_label}\n\n"
            section += f"**Đề bài:**\n{s.content}\n\n"
            section += f"**Lời giải:**\n{s.solution}\n\n"
            section += "---\n\n"
            parts.append(section)

        n_errors = sum(1 for s in solutions if s.error)
        total = len(solutions)

        report = "# 📝 Lời Giải Đề Thi\n\n"
        report += f"**Tổng số câu:** {total}"
        if n_errors:
            report += f" (⚠️ {n_errors} câu gặp lỗi)"
        report += f" | **Thời gian:** {elapsed:.1f}s\n\n"
        report += "".join(parts)

        return ExamSolverResult(
            total_questions=total,
            solutions=solutions,
            report_markdown=report,
            skill_stats=skill_stats,
            raw_ocr=raw_ocr,
            ocr_engine_used=self.ocr_engine_name if hasattr(self, 'ocr_engine_name') else "cloud",
            elapsed_seconds=elapsed,
            extracted_images=extracted_images or [],
        )
