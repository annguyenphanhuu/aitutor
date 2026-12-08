"""Một luồng riêng, DUY NHẤT, cho mọi thao tác PyMuPDF.

Vì sao không dùng ``asyncio.to_thread``?
    PyMuPDF (MuPDF) không hỗ trợ chạy trên nhiều luồng cùng lúc — tài liệu
    chính thức cảnh báo có thể cho kết quả sai hoặc làm crash cả tiến trình
    Python. ``to_thread`` dùng thread pool mặc định nhiều worker, nên hai
    người upload PDF cùng lúc sẽ chạy MuPDF song song trên hai luồng.

    Ngược lại, chạy thẳng trong event loop thì an toàn nhưng treo toàn bộ
    server trong lúc rasterize (~0.4s/trang scan ở 300 DPI).

Executor 1 worker giải quyết cả hai: event loop không bị chặn, còn mọi lệnh
MuPDF được xếp hàng và chạy lần lượt trên cùng một luồng. Đánh đổi: các
request PDF đồng thời phải chờ nhau ở phần rasterize (phần gọi API vẫn song
song). Nếu sau này đó là nút thắt, chuyển sang ProcessPoolExecutor.

Một ``fitz.Document`` mở bằng ``submit_pdf_task`` có thể được giữ lại giữa các
lần gọi, miễn là MỌI thao tác trên nó (kể cả ``close``) đều đi qua đây.
"""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

T = TypeVar("T")

PDF_THREAD_NAME_PREFIX = "pymupdf"

_PDF_EXECUTOR = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix=PDF_THREAD_NAME_PREFIX,
)


def submit_pdf_task(fn: Callable[..., T], *args: Any, **kwargs: Any) -> asyncio.Future[T]:
    """Xếp ``fn(*args, **kwargs)`` vào luồng PyMuPDF, trả về Future NGAY.

    Dùng khi muốn bắt đầu việc trước rồi mới await (ví dụ render sẵn trang kế
    tiếp trong lúc chờ OCR trang hiện tại).
    """
    loop = asyncio.get_running_loop()
    return loop.run_in_executor(_PDF_EXECUTOR, functools.partial(fn, *args, **kwargs))


async def run_pdf_task(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Chạy ``fn`` trên luồng PyMuPDF và chờ kết quả."""
    return await submit_pdf_task(fn, *args, **kwargs)
