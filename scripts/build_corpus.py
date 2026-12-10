#!/usr/bin/env python3
"""Build versioned, page-grounded course passages and originals from lectures/ PDFs.

Only the PDF text layer is extracted. Images, diagrams, and missing text are
never described by a language model or silently substituted with OCR output.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile

import pypdf
from pypdf import PdfReader


MAX_CHARS = 1600
SCHEMA_VERSION = "course-text-v2"
FOOTER = re.compile(r"(?P<label>.+ / [^|\n]+?)\s*\|\s*(?P<page>\d+) of (?P<total>\d+)$")


def clean_text(text: str) -> str:
    """Apply the original extraction pipeline's conservative whitespace cleanup.

    Keep line/paragraph boundaries and code indentation; do not rewrite words,
    mathematical expressions, or content that would require visual inference.
    """
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split one page without truncation, preferring paragraphs and sentences.

    A sentence longer than the limit falls back to line or word boundaries.
    An indivisible overlong token is rejected rather than silently cut or lost.
    Chunks contain only canonical page text, with no injected heading context.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    remaining = text.strip()
    if any(len(word) > max_chars for word in remaining.split()):
        raise ValueError(f"An extracted word/token exceeds the {max_chars}-character chunk limit")
    chunks = []
    while len(remaining) > max_chars:
        prefix = remaining[:max_chars + 1]
        paragraphs = [m.start() for m in re.finditer(r"\n[ \t]*\n", prefix)
                      if m.start() >= max_chars // 3]
        sentences = [m.start() for m in re.finditer(r"(?<=[.!?])[\"'’”\)\]]*\s+", prefix)]
        # Include a sentence's closing quote/bracket in its canonical chunk.
        sentences = [p + len(re.match(r"[\"'’”\)\]]*", prefix[p:]).group()) for p in sentences]
        lines = [m.start() for m in re.finditer(r"\n", prefix)
                 if m.start() >= max_chars // 3]
        words = [m.start() for m in re.finditer(r"\s+", prefix) if m.start() > 0]
        boundaries = paragraphs or sentences or lines or words
        boundary = max(p for p in boundaries if p <= max_chars)
        chunks.append(remaining[:boundary].strip())
        remaining = remaining[boundary:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _discover_pdfs(input_root: Path) -> list[Path]:
    if not input_root.is_dir():
        raise ValueError("The PDF input root must be a directory")
    root = input_root.resolve()
    paths = []
    for category in ("lectures",):
        directory = input_root / category
        if directory.is_symlink():
            raise ValueError(f"Source symlink is not allowed: {category}")
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Source symlink or path outside the PDF input root")
            if path.is_file() and path.suffix.lower() == ".pdf":
                paths.append(path)
    if not paths:
        raise ValueError("No PDF files found in the lectures/ directory")
    return sorted(paths, key=lambda path: path.relative_to(input_root).as_posix())


def _safe_output(output_dir: Path) -> None:
    """Reject output links before either cleanup or writes can follow them."""
    for path in (output_dir, output_dir / "pages", output_dir / "pdfs", output_dir / "lectures.json", output_dir / "manifest.json"):
        if path.is_symlink():
            raise ValueError("Output symlinks are not allowed")
    for name in ("pages", "pdfs"):
        directory=output_dir/name
        if directory.exists():
            if not directory.is_dir():
                raise ValueError(f"The generated {name} output must be a directory")
            for path in directory.rglob("*"):
                if path.is_symlink():
                    raise ValueError(f"Output symlinks are not allowed inside generated {name}")


def _slug(stem: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:90] or "document"


def _clean_pages(raw_pages: list[str]) -> tuple[list[str], int]:
    """Remove only a repeated, correctly numbered last-line footer template."""
    pages = [clean_text(raw) for raw in raw_pages]
    candidates = {}
    for index, text in enumerate(pages, start=1):
        last = text.split("\n")[-1]
        match = FOOTER.fullmatch(last.strip())
        if match and int(match["page"]) == index and int(match["total"]) == len(pages):
            candidates[index] = match["label"].strip()
    labels = Counter(candidates.values())
    repeated = {label for label, count in labels.items() if count >= max(3, len(pages) * 0.6)}
    removed = 0
    for index, label in candidates.items():
        if label in repeated:
            pages[index - 1] = "\n".join(pages[index - 1].split("\n")[:-1]).strip()
            removed += 1
    return pages, removed


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def build_corpus(input_root: Path, output_dir: Path) -> dict:
    """Extract lecture PDFs into stable passages and retain their original files.

    All extraction and validation complete before existing output is changed.
    Cleanup is restricted to generated chunk filenames in output/pages. Source
    PDFs and unrelated files in either directory are never removed or changed.
    """
    input_root, output_dir = Path(input_root), Path(output_dir)
    pdfs = _discover_pdfs(input_root)
    _safe_output(output_dir)
    if any(path.resolve().is_relative_to((output_dir / "pages").resolve()) for path in pdfs):
        raise ValueError("The generated pages directory cannot contain source PDFs")

    sources = []
    for path in pdfs:
        sources.append({"file": path.relative_to(input_root).as_posix(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    version_spec = {"schema": SCHEMA_VERSION, "pypdf": pypdf.__version__,
                    "max_chars": MAX_CHARS, "sources": sources}
    version_hash = hashlib.sha256(_json_text(version_spec).encode("utf-8")).hexdigest()[:20]
    corpus_version = f"{SCHEMA_VERSION}-{version_hash}"
    slugs = [_slug(path.stem) for path in pdfs]
    duplicate_slugs = {slug for slug, count in Counter(slugs).items() if count > 1}
    passages, documents = [], []

    for path, source, slug in zip(pdfs, sources, slugs):
        if slug in duplicate_slugs:
            slug += "-" + hashlib.sha256(source["file"].encode("utf-8")).hexdigest()[:10]
        try:
            reader = PdfReader(path)
            raw_pages, errors = [], {}
            for page_no, page in enumerate(reader.pages, start=1):
                try:
                    raw_pages.append(page.extract_text() or "")
                except Exception as exc:
                    # Keep the original page number and an explicit extraction
                    # failure; do not invent text for a failed or image-only page.
                    raw_pages.append("")
                    errors[page_no] = f"Text extraction failed ({type(exc).__name__}); no OCR was performed."
            pdf_title = clean_text(str(reader.metadata.title or "")) if reader.metadata else ""
        except Exception as exc:
            raise ValueError(f"Cannot read PDF {source['file']} ({type(exc).__name__})") from exc

        title = path.stem.replace("-", " ").title() if path.relative_to(input_root).parts[0] == "lectures" else (pdf_title or path.stem)
        pages, removed_footers = _clean_pages(raw_pages)
        warnings, empty_pages, page_status = [], [], []
        start_count = len(passages)
        for page_no, text in enumerate(pages, start=1):
            chunks = split_text(text)
            if not chunks:
                empty_pages.append(page_no)
                reason = errors.get(page_no, "No extractable text; page may be blank or image-only. No OCR was performed.")
                warnings.append({"page": page_no, "reason": reason})
            page_status.append({"page": page_no, "status": "text_extraction_failed" if page_no in errors else ("text" if chunks else "no_text"),
                                "passages": len(chunks)})
            for chunk_no, chunk in enumerate(chunks, start=1):
                passages.append({"id": f"{slug}:{source['sha256'][:16]}:p{page_no:03d}:c{chunk_no:02d}",
                                 "document": title, "page": page_no, "text": chunk,
                                 "path": f"pages/{slug}/p{page_no:03d}-c{chunk_no:02d}.txt",
                                 "corpus_version": corpus_version})
        documents.append({**source, "id": slug, "filename": path.name,
                          "pdf_path": f"pdfs/{slug}.pdf", "title": title, "pdf_title": pdf_title,
                          "pages": len(pages), "passages": len(passages) - start_count,
                          "empty_pages": empty_pages, "missing_text_warnings": warnings,
                          "removed_numbered_footers": removed_footers, "page_status": page_status})

    manifest = {"total_documents": len(documents), "total_pages": sum(doc["pages"] for doc in documents),
                "total_passages": len(passages), "corpus_version": corpus_version,
                "extraction": {"engine": "pypdf", "version": pypdf.__version__, "max_chunk_characters": MAX_CHARS,
                               "ocr": False, "limitations": "PDF text layer only; embedded images and diagrams are not interpreted. Reading order and mathematical symbols may reflect PDF extraction artifacts."},
                "docs": documents}

    output_dir.mkdir(parents=True, exist_ok=True)
    # Stage generated files on the same filesystem, then replace only our owned
    # output paths. Unlink/replace semantics also avoid writing through hardlinks.
    with tempfile.TemporaryDirectory(prefix=".corpus-build-", dir=output_dir) as staging:
        staging_dir = Path(staging)
        (staging_dir / "pages").mkdir()
        (staging_dir / "pdfs").mkdir()
        for original,document in zip(pdfs,documents):
            payload=original.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=document['sha256']:
                raise ValueError('Source PDF changed during extraction; rebuild from a stable file.')
            (staging_dir/document['pdf_path']).write_bytes(payload)
        for passage in passages:
            destination = staging_dir / passage["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(passage["text"], encoding="utf-8")
        (staging_dir / "lectures.json").write_text(_json_text(passages), encoding="utf-8")
        (staging_dir / "manifest.json").write_text(_json_text(manifest), encoding="utf-8")
        _safe_output(output_dir)
        pages_dir = output_dir / "pages"
        expected_paths = {passage["path"] for passage in passages}
        pages_dir.mkdir(exist_ok=True)
        (output_dir/'pdfs').mkdir(exist_ok=True)
        for document in documents:
            (staging_dir/document['pdf_path']).replace(output_dir/document['pdf_path'])
        for old in pages_dir.rglob("*"):
            if (old.is_file() and re.fullmatch(r"p\d{3,}-c\d{2,}\.txt", old.name)
                    and old.relative_to(output_dir).as_posix() not in expected_paths):
                old.unlink()
        for passage in passages:
            destination = output_dir / passage["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging_dir / passage["path"]).replace(destination)
        (staging_dir / "lectures.json").replace(output_dir / "lectures.json")
        (staging_dir / "manifest.json").replace(output_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Root containing the lectures/ PDFs; guides are excluded")
    parser.add_argument("--output", default=Path("corpus"), type=Path, help="Generated corpus directory")
    args = parser.parse_args()
    try:
        manifest = build_corpus(args.input, args.output)
    except ValueError as exc:
        parser.exit(1, f"Corpus build failed: {exc}\n")
    print(f"Built {manifest['total_documents']} documents, {manifest['total_pages']} original PDF pages, "
          f"{manifest['total_passages']} passages ({manifest['corpus_version']})")


if __name__ == "__main__":
    main()
