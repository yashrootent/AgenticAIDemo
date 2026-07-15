from backend.schemas import Source
from backend.search import dedupe_sources


def test_dedupe_sources_normalizes_case_and_trailing_slash():
    sources = [
        Source(title="One", url="https://example.com/page/"),
        Source(title="Duplicate", url="https://EXAMPLE.com/page"),
        Source(title="Two", url="https://other.example/page"),
    ]
    result = dedupe_sources(sources)
    assert [source.title for source in result] == ["One", "Two"]

