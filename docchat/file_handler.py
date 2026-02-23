from __future__ import annotations

import hashlib
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from . import settings


class DocumentProcessor:
    def __init__(self) -> None:
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def validate_files(self, files: List) -> None:
        total_size = sum(Path(file.name).stat().st_size for file in files)
        if total_size > settings.MAX_TOTAL_SIZE:
            raise ValueError(
                f"Total file size exceeds {settings.MAX_TOTAL_SIZE // (1024 * 1024)} MB limit."
            )

    def process(self, files: List) -> List[Document]:
        if not files:
            raise ValueError("Please upload at least one file.")

        self.validate_files(files)
        all_chunks: list[Document] = []
        seen_chunks: set[str] = set()

        for file in files:
            file_path = Path(file.name)
            content = file_path.read_bytes()
            file_hash = self._generate_hash(content)
            cache_path = settings.CACHE_DIR / f"{file_hash}.pkl"

            if self._is_cache_valid(cache_path):
                chunks = self._load_from_cache(cache_path)
            else:
                chunks = self._process_file(file_path)
                self._save_to_cache(chunks, cache_path)

            for chunk in chunks:
                key = self._generate_hash(chunk.page_content.encode("utf-8"))
                if key not in seen_chunks:
                    seen_chunks.add(key)
                    all_chunks.append(chunk)

        if not all_chunks:
            raise ValueError("No valid text content could be extracted from uploaded files.")

        return all_chunks

    def _process_file(self, file_path: Path) -> List[Document]:
        ext = file_path.suffix.lower()
        if ext not in {".pdf", ".docx", ".txt", ".md"}:
            return []

        if ext == ".pdf":
            text = self._extract_pdf(file_path)
        elif ext == ".docx":
            text = self._extract_docx(file_path)
        else:
            text = file_path.read_text(encoding="utf-8", errors="ignore")

        text = (text or "").strip()
        if not text:
            return []

        md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=self.headers_to_split_on)
        md_docs = md_splitter.split_text(text)

        if not md_docs:
            md_docs = [Document(page_content=text, metadata={"source": str(file_path)})]

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
        docs: list[Document] = []
        for d in md_docs:
            for piece in text_splitter.split_text(d.page_content):
                docs.append(
                    Document(
                        page_content=piece,
                        metadata={**d.metadata, "source": str(file_path)},
                    )
                )
        return docs

    @staticmethod
    def _extract_pdf(file_path: Path) -> str:
        reader = PdfReader(str(file_path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n\n".join(pages)

    @staticmethod
    def _extract_docx(file_path: Path) -> str:
        doc = DocxDocument(str(file_path))
        return "\n".join(p.text for p in doc.paragraphs)

    @staticmethod
    def _generate_hash(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def _save_to_cache(chunks: List[Document], cache_path: Path) -> None:
        with open(cache_path, "wb") as f:
            pickle.dump({"ts": datetime.utcnow(), "chunks": chunks}, f)

    @staticmethod
    def _load_from_cache(cache_path: Path) -> List[Document]:
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data["chunks"]

    @staticmethod
    def _is_cache_valid(cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        max_age = timedelta(days=settings.CACHE_EXPIRE_DAYS)
        modified = datetime.utcfromtimestamp(cache_path.stat().st_mtime)
        return datetime.utcnow() - modified <= max_age
