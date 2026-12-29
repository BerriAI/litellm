from typing import Final

from litellm.rag.text_splitters.recursive_character_text_splitter import RecursiveCharacterTextSplitter


def test_paragraphs_that_do_not_fit_together_become_separate_chunks() -> None:
    paragraphs: Final = ["a" * 600, "b" * 600, "c" * 600]

    chunks: Final = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_text(
        "\n\n".join(paragraphs)
    )

    assert chunks == paragraphs


def test_overlap_is_dropped_when_keeping_it_would_exceed_the_chunk_size() -> None:
    chunks: Final = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_text(
        "\n\n".join(["a" * 190, "b" * 190, "c" * 900])
    )

    assert chunks == ["a" * 190 + "\n\n" + "b" * 190, "c" * 900]


def test_neighbouring_chunks_share_the_overlap_that_fits() -> None:
    chunks: Final = RecursiveCharacterTextSplitter(chunk_size=11, chunk_overlap=5).split_text("aaa bbb ccc ddd eee")

    assert chunks == ["aaa bbb ccc", "ccc ddd eee"]


def test_text_that_exactly_fills_a_chunk_is_not_split() -> None:
    assert RecursiveCharacterTextSplitter(chunk_size=8, chunk_overlap=0).split_text("aaaa bbb") == ["aaaa bbb"]
