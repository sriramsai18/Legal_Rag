"""Redletter: the app's pages and its HTTP API over ``AskService``.

Meant for this machine: it has no user accounts.
"""

from __future__ import annotations

import mimetypes
import threading
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import pymupdf
from fastapi import FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from legalrag.about import GateResult
from legalrag.errors import (
    ConfigError,
    LegalRagError,
    LLMError,
    ScopeRequiredError,
    UnknownDocumentError,
)
from legalrag.library import LibraryEntry
from legalrag.opening import UI_DIR
from legalrag.review import Decision, ReviewItem
from legalrag.service import AskService, BusyError, Reply

LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")
MAX_QUESTION_CHARS = 500
MAX_CONTRACTS = 4
PAGE_DPI = 144  # sharp at the size the app shows
_STATUS = {
    BusyError: 503,
    LLMError: 503,
    UnknownDocumentError: 404,
    ScopeRequiredError: 422,
    ConfigError: 422,
}


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    doc_ids: list[Annotated[str, Field(max_length=200)]] = Field(
        min_length=1, max_length=MAX_CONTRACTS
    )


class ReviewDecision(BaseModel):
    decision: Decision
    note: str = Field(default="", max_length=2000)


class ContractDetail(BaseModel):
    doc_id: str
    title: str
    parties: list[str]
    pages: list[dict[str, float]]  # width and height, to place the evidence boxes


ModelState = Literal["ready", "model_missing", "not_running", "unknown"]


class Status(BaseModel):
    """Can a question be answered right now?"""

    state: ModelState
    model: str


class About(BaseModel):
    model: str
    result: GateResult | None  # None: nothing measured with these settings, so nothing is claimed
    warns: bool = False  # are doubtful answers marked?


# The page may load nothing from elsewhere and nothing may frame it. No inline script or style.
PAGE_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
# Windows takes these from the registry, where ".js" is often "text/plain": the page stays blank.
for _suffix, _kind in ((".js", "text/javascript"), (".css", "text/css"), (".woff2", "font/woff2")):
    mimetypes.add_type(_kind, _suffix)


def create_app(
    service: AskService,
    pdfs: dict[str, Path],
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
    *,
    model: str = "",
    model_state: Callable[[], ModelState] = lambda: "unknown",
    result: GateResult | None = None,
    warns: bool = False,
) -> FastAPI:
    app = FastAPI(title="Redletter", version="0.1.0")

    @app.middleware("http")
    async def headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/ui/"):  # ask each time, so that an update shows at once
            response.headers["Cache-Control"] = "no-cache"
        return response

    # Without this check a web page could reach the API through a host name that points here.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    render_lock = threading.Lock()  # PyMuPDF is not thread-safe

    @app.exception_handler(LegalRagError)
    def on_error(_request: Request, exc: LegalRagError) -> JSONResponse:
        """A failure is reported as a failure; it never looks like an answer."""
        status = next((code for kind, code in _STATUS.items() if isinstance(exc, kind)), 500)
        detail = str(exc) if status in (404, 422) or isinstance(exc, BusyError) else (
            "The language model did not return a usable reply, so nothing is shown."
            if status == 503 else "Internal error."
        )  # fmt: skip
        return JSONResponse({"detail": detail, "error": type(exc).__name__}, status_code=status)

    def pdf_of(doc_id: str) -> Path:
        service.document(doc_id)  # raises for unknown ids
        path = pdfs.get(doc_id)
        if path is None or not path.is_file():
            raise HTTPException(404, "the PDF of this contract is not on this machine")
        return path

    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        policy = {"Content-Security-Policy": PAGE_POLICY, "Cache-Control": "no-cache"}
        return FileResponse(UI_DIR / "index.html", headers=policy)

    @app.get("/about")
    def about() -> About:
        return About(model=model, result=result, warns=warns)

    @app.get("/status")
    def status() -> Status:
        return Status(state=model_state(), model=model)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "contracts": len(service.contracts)}

    @app.get("/contracts")
    def contracts() -> list[LibraryEntry]:
        return service.library

    @app.get("/contracts/{doc_id}")
    def contract(doc_id: str) -> ContractDetail:
        doc = service.document(doc_id)
        return ContractDetail(
            doc_id=doc_id, title=service.contracts[doc_id], parties=doc.parties,
            pages=[{"width": p.width, "height": p.height} for p in doc.pages],
        )  # fmt: skip

    @app.get("/contracts/{doc_id}/pdf")
    def pdf(doc_id: str) -> FileResponse:
        return FileResponse(pdf_of(doc_id), media_type="application/pdf")

    @app.get("/contracts/{doc_id}/pages/{page}.png")
    def page_image(doc_id: str, page: Annotated[int, PathParam(ge=1)]) -> Response:
        path = pdf_of(doc_id)
        with render_lock, pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
            if page > document.page_count:
                raise HTTPException(404, "no such page")
            image: bytes = document[page - 1].get_pixmap(dpi=PAGE_DPI).tobytes("png")
        return Response(
            image, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.post("/ask")
    def ask(body: Ask) -> Reply:
        return service.ask(body.question, body.doc_ids)

    @app.get("/reviews")
    def reviews(open_only: bool = True) -> list[ReviewItem]:
        return service.reviews.items(open_only)

    @app.post("/reviews/{item_id}")
    def decide(item_id: int, body: ReviewDecision) -> dict[str, bool]:
        if not service.reviews.decide(item_id, body.decision, body.note):
            raise HTTPException(404, "no open review with this id")
        return {"saved": True}

    return app
