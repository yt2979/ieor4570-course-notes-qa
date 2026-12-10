"""Exercise real PDF extraction and stable, safe canonical corpus generation."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


BUILDER = Path(__file__).resolve().parents[1] / "scripts" / "build_corpus.py"


def load_builder():
    assert BUILDER.exists(), "The requested PDF corpus builder has not been implemented"
    spec = importlib.util.spec_from_file_location("build_corpus", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_pdf(path, pages, title="Lecture: Tools"):
    """Make small text PDFs without optional PDF rendering dependencies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_metadata({"/Title": title})
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
            })
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines = escaped.splitlines()
            commands = ["BT /F1 12 Tf 30 750 Td 16 TL"]
            for index, line in enumerate(lines):
                if index:
                    commands.append("T*")
                commands.append(f"({line}) Tj")
            commands.append("ET")
            stream = DecodedStreamObject()
            stream.set_data("\n".join(commands).encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as handle:
        writer.write(handle)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(output):
    return {str(path.relative_to(output)): path.read_bytes()
            for path in sorted(output.rglob("*")) if path.is_file()}


def test_build_preserves_title_page_and_exact_canonical_text(tmp_path):
    builder = load_builder()
    source = tmp_path / "input"
    pdf = source / "lectures" / "tools.pdf"
    write_pdf(pdf, ["Tool schemas describe the allowed arguments.", "", "The third original PDF page."],
              title="Harnesses and Tool Calling")
    write_pdf(source / "guides" / "setup.pdf", ["Install Python before running this project."],
              title="UV & Python Setup Guide")
    # Unrelated material must not leak into the course corpus.
    write_pdf(source / "private" / "discussion.pdf", ["Student record"], title="Private")
    output = tmp_path / "corpus"
    manifest = builder.build_corpus(source, output)
    passages = read_json(output / "lectures.json")

    assert manifest == read_json(output / "manifest.json")
    assert (manifest["total_documents"], manifest["total_pages"], manifest["total_passages"]) == (1, 3, 2)
    assert [doc["file"] for doc in manifest["docs"]] == ["lectures/tools.pdf"]
    tools = next(doc for doc in manifest["docs"] if doc["file"] == "lectures/tools.pdf")
    assert tools["sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert tools["title"] == "Tools"
    assert tools["pdf_title"] == "Harnesses and Tool Calling"
    assert tools["filename"] == "tools.pdf"
    assert tools["id"] == "tools"
    assert (output / tools["pdf_path"]).read_bytes() == pdf.read_bytes()
    assert tools["empty_pages"] == [2]
    assert tools["missing_text_warnings"][0]["page"] == 2
    assert "OCR" in tools["missing_text_warnings"][0]["reason"]
    assert [p["page"] for p in passages if p["document"] == tools["title"]] == [1, 3]
    for passage in passages:
        assert set(passage) == {"id", "document", "page", "text", "path", "corpus_version"}
        assert passage["corpus_version"] == manifest["corpus_version"]
        assert (output / passage["path"]).read_text(encoding="utf-8") == passage["text"]
        assert not Path(passage["path"]).is_absolute()
        assert 0 < len(passage["text"]) <= 1600
    assert str(tmp_path) not in json.dumps(manifest)
    assert "Student record" not in json.dumps(passages)


def test_repeated_build_has_identical_manifest_ids_and_files(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    write_pdf(source / "lectures" / "b.pdf", ["A second document."], "Second")
    write_pdf(source / "lectures" / "a.pdf", ["A first document."], "First")
    before_sources = snapshot(source)
    first_manifest = builder.build_corpus(source, output)
    first_output = snapshot(output)
    assert builder.build_corpus(source, output) == first_manifest
    assert snapshot(output) == first_output
    assert snapshot(source) == before_sources


def test_changed_pdf_changes_ids_version_and_removes_only_stale_generated_pages(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    pdf = source / "lectures" / "tools.pdf"
    write_pdf(pdf, ["The original course content."])
    first = builder.build_corpus(source, output)
    original_ids = {p["id"] for p in read_json(output / "lectures.json")}
    stale = output / "pages" / "stale" / "p999-c01.txt"
    stale.parent.mkdir()
    stale.write_text("Old generated text")
    keep = output / "keep.txt"
    keep.write_text("Unrelated user file")
    write_pdf(pdf, ["The updated course content."])
    second = builder.build_corpus(source, output)
    assert second["corpus_version"] != first["corpus_version"]
    assert original_ids.isdisjoint(p["id"] for p in read_json(output / "lectures.json"))
    assert not stale.exists()
    assert keep.read_text() == "Unrelated user file"
    assert pdf.exists()


def test_cleanup_preserves_user_pdfs_and_notes_even_inside_pages(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    write_pdf(source / "lectures" / "tools.pdf", ["Course content."])
    builder.build_corpus(source, output)
    user_pdf = output / "pages" / "user-original.pdf"
    write_pdf(user_pdf, ["An original document that must never be deleted."])
    notes = output / "pages" / "notes.txt"
    notes.write_text("User notes")
    original_pdf_bytes = user_pdf.read_bytes()
    builder.build_corpus(source, output)
    assert user_pdf.exists(), "Cleanup must never delete user PDFs"
    assert user_pdf.read_bytes() == original_pdf_bytes
    assert notes.read_text() == "User notes"


def test_chunker_keeps_complete_sentences_when_they_fit_and_never_loses_words():
    builder = load_builder()
    sentence = "An agent validates the tool arguments before the tool executes."
    text = " ".join([sentence] * 90)
    chunks = builder.split_text(text)
    assert len(chunks) > 1
    assert all(chunk.endswith(".") for chunk in chunks)
    assert all(len(chunk) <= 1600 for chunk in chunks)
    assert " ".join(chunks) == text


def test_long_sentence_splits_at_words_with_no_truncation():
    builder = load_builder()
    words = [f"parameter{index:04d}" for index in range(700)]
    text = " ".join(words)
    chunks = builder.split_text(text)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1600 for chunk in chunks)
    assert " ".join(chunks).split() == words
    with pytest.raises(ValueError, match="word|token"):
        builder.split_text("x" * 1601)


def test_chunker_prefers_paragraph_boundaries():
    builder = load_builder()
    first = " ".join(["schema"] * 120) + "."
    second = " ".join(["validation"] * 120) + "."
    assert builder.split_text(first + "\n\n" + second) == [first, second]


def test_repeated_numbered_slide_footer_is_removed_but_body_is_preserved(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    pages = [f"Learning objective {p}.\nAuthor / IEOR4570 / Tools | {p} of 3" for p in range(1, 4)]
    write_pdf(source / "lectures" / "tools.pdf", pages)
    builder.build_corpus(source, output)
    assert [p["text"] for p in read_json(output / "lectures.json")] == [
        f"Learning objective {p}." for p in range(1, 4)]
    # Similar-looking body content on a single page is not a repeated footer.
    write_pdf(source / "lectures" / "body.pdf", ["A citation | 1 of 1"])
    builder.build_corpus(source, output)
    assert any(p["text"] == "A citation | 1 of 1" for p in read_json(output / "lectures.json"))


def test_unsafe_names_are_resolved_to_unique_safe_paths(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    for name in ["A B.pdf", "a-b.pdf", "..\\unsafe @ name.pdf"]:
        write_pdf(source / "lectures" / name, ["Same actual content."], title="A human title / ../")
    builder.build_corpus(source, output)
    passages = read_json(output / "lectures.json")
    assert len({p["id"] for p in passages}) == 3
    assert len({p["path"] for p in passages}) == 3
    for passage in passages:
        path = Path(passage["path"])
        assert path.parts[0] == "pages"
        assert ".." not in path.parts
        assert "\\" not in passage["path"]
        assert (output / path).resolve().is_relative_to(output.resolve())


def test_external_source_symlink_is_rejected_without_output_mutation(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    external = tmp_path / "private.pdf"
    write_pdf(external, ["Private material."])
    (source / "lectures").mkdir(parents=True)
    (source / "lectures" / "private.pdf").symlink_to(external)
    with pytest.raises(ValueError, match="symlink|outside"):
        builder.build_corpus(source, output)
    assert not output.exists()


@pytest.mark.parametrize("target", ["pages", "pages/nested", "pdfs", "pdfs/nested", "lectures.json", "manifest.json"])
def test_output_symlinks_cannot_escape_cleanup_or_writes(tmp_path, target):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    write_pdf(source / "lectures" / "tools.pdf", ["Public course content."])
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "protected.txt"
    protected.write_text("Do not change")
    link = output / target
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside if "pages" in target or "pdfs" in target else protected)
    with pytest.raises(ValueError, match="symlink"):
        builder.build_corpus(source, output)
    assert protected.read_text() == "Do not change"


def test_no_course_pdfs_fails_before_touching_existing_output(tmp_path):
    builder = load_builder()
    source, output = tmp_path / "input", tmp_path / "corpus"
    source.mkdir()
    output.mkdir()
    (output / "lectures.json").write_text("[]")
    before = snapshot(output)
    with pytest.raises(ValueError, match="PDF"):
        builder.build_corpus(source, output)
    assert snapshot(output) == before


def test_generated_course_inventory_and_canonical_passages():
    """Verify the shipped complete corpus without depending on private PDF paths."""
    root = BUILDER.parents[1] / "corpus"
    manifest_path = root / "manifest.json"
    assert manifest_path.exists(), "Generate the 16-lecture course corpus"
    manifest, passages = read_json(manifest_path), read_json(root / "lectures.json")
    assert manifest["total_documents"] == 16
    assert manifest["total_pages"] == 612
    assert len(manifest["docs"]) == 16
    assert sum(doc["pages"] for doc in manifest["docs"]) == 612
    assert manifest["total_passages"] == len(passages)
    assert sum(doc["passages"] for doc in manifest["docs"]) == len(passages)
    assert sum(doc["file"].startswith("lectures/") for doc in manifest["docs"]) == 16
    assert sum(doc["file"].startswith("guides/") for doc in manifest["docs"]) == 0
    assert len({p["id"] for p in passages}) == len(passages)
    assert len({p["path"] for p in passages}) == len(passages)
    assert 500 <= len(passages) < 1100
    totals = {doc["title"]: doc["pages"] for doc in manifest["docs"]}
    for passage in passages:
        assert 1 <= passage["page"] <= totals[passage["document"]]
        assert passage["corpus_version"] == manifest["corpus_version"]
        assert 0 < len(passage["text"]) <= 1600
        assert (root / passage["path"]).read_text(encoding="utf-8") == passage["text"]
