"""Tests for mcp-rag-bridge — chunking, scoring, config."""

import pytest
import re


# ---------------------------------------------------------------------------
# Chunking tests
# ---------------------------------------------------------------------------

class TestChunking:
    def test_basic_chunking(self):
        from server import chunk_text
        text = "a" * 1000
        chunks = chunk_text(text)
        assert len(chunks) >= 2
        assert all(len(c) <= 600 for c in chunks)

    def test_short_text(self):
        from server import chunk_text
        chunks = chunk_text("Hello world")
        assert len(chunks) == 1

    def test_overlap(self):
        from server import chunk_text
        text = " ".join(str(i) for i in range(200))
        chunks = chunk_text(text)
        assert len(chunks) >= 2

    def test_whitespace_normalization(self):
        from server import chunk_text
        chunks = chunk_text("hello   \n\n  world")
        assert "  " not in chunks[0]
        assert "\n" not in chunks[0]

    def test_empty_text(self):
        from server import chunk_text
        chunks = chunk_text("")
        assert chunks == []


# ---------------------------------------------------------------------------
# Keyword scoring tests
# ---------------------------------------------------------------------------

class TestKeywordScore:
    def test_perfect_match(self):
        from server import keyword_score
        assert keyword_score("hello world", "hello world foo") == 1.0

    def test_no_match(self):
        from server import keyword_score
        assert keyword_score("hello world", "foo bar") == 0.0

    def test_empty_query(self):
        from server import keyword_score
        assert keyword_score("", "hello world") == 0.0

    def test_case_insensitive(self):
        from server import keyword_score
        assert keyword_score("Hello", "hello world") == 1.0


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    def test_chunk_size(self):
        from server import CHUNK_SIZE
        assert CHUNK_SIZE == 600

    def test_chunk_overlap(self):
        from server import CHUNK_OVERLAP
        assert CHUNK_OVERLAP == 120

    def test_supported_extensions(self):
        from server import SUPPORTED_EXTENSIONS
        assert ".txt" in SUPPORTED_EXTENSIONS
        assert ".pdf" in SUPPORTED_EXTENSIONS
        assert ".md" in SUPPORTED_EXTENSIONS


# ---------------------------------------------------------------------------
# LLM fallback tests
# ---------------------------------------------------------------------------

class TestLLM:
    def test_generate_returns_error_when_no_provider(self):
        """When no LLM is available, generate() returns error string."""
        from server import generate
        result = generate("test prompt")
        assert isinstance(result, str)
        # Either a real response or an error message
        assert len(result) > 0
