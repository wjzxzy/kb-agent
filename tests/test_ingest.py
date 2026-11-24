"""切分的边界测试：这些用例才是"切分对不对"的证据，不是肉眼抽 5 个 chunk。"""

from __future__ import annotations

from app import config, ingest


def _sections(text: str, title: str = "doc"):
    return ingest.split_sections(text, fallback_title=title)


def _chunks(text: str, doc: str = "doc"):
    """按文档级序号切分：seq 必须跨节累加，否则同段落会撞 id。"""
    chunks, seq = [], 0
    for sec in _sections(text):
        part = ingest.chunk_section(sec, doc, seq)
        seq += len(part)
        chunks.extend(part)
    return chunks


def test_empty_file_makes_no_chunk():
    assert _sections("") == []
    assert _sections("\n\n\n") == []


def test_heading_only_section_is_dropped():
    sections = _sections("# 只有标题\n## 也是标题\n")
    assert sections == []  # 纯标题节不能变成空 chunk


def test_preamble_before_first_heading_kept():
    text = "开头这段没有标题，但也是内容。\n\n# 第一节\n正文一"
    sections = _sections(text, title="我的笔记")
    assert sections[0].path == "我的笔记"
    assert "开头这段" in sections[0].body
    assert sections[1].path == "第一节"


def test_hash_inside_code_fence_is_not_heading():
    text = "# 真标题\n\n```python\n## 这是注释，不是标题\nprint(1)\n```\n\n正文"
    sections = _sections(text)
    assert len(sections) == 1
    assert "## 这是注释" in sections[0].body


def test_heading_path_tracks_hierarchy():
    text = "# A\n## B\n### C\n正文\n## D\n正文2"
    paths = [s.path for s in _sections(text)]
    assert paths == ["A > B > C", "A > D"]


def test_code_block_is_never_split_across_chunks():
    code = "```python\n" + "\n".join(f"x{i} = {i}  # 一行注释" for i in range(80)) + "\n```"
    text = "# 标题\n\n" + "\n\n".join([f"第{i}段正文，" + "内容" * 60 for i in range(5)]) + "\n\n" + code
    chunks = _chunks(text)
    holders = [c for c in chunks if "x0 = 0" in c.text]
    assert len(holders) == 1
    assert "x79 = 79" in holders[0].text  # 整个代码块在同一 chunk 里
    assert holders[0].has_code


def test_long_section_splits_into_target_sized_chunks():
    body = "\n\n".join(f"第{i}段。" + "这是一个用来测试切分的句子，" * 8 for i in range(12))
    text = "# 长节\n\n" + body
    chunks = _chunks(text)
    assert len(chunks) >= 2
    # 允许个别块因"不留碎块"超过目标，但不能突破上限
    assert all(c.n_chars <= config.CHUNK_MAX_CHARS + 20 for c in chunks)


def test_consecutive_chunks_overlap():
    body = "\n\n".join(f"第{i}段。" + "重叠测试用的句子内容，" * 10 for i in range(10))
    chunks = _chunks("# 节\n\n" + body)
    assert len(chunks) >= 2
    for prev, nxt in zip(chunks, chunks[1:]):
        tail = nxt.text.split("\n\n")[1]
        assert tail in prev.text  # 重叠部分的原文必须真来自上一块


def test_table_is_kept_whole():
    table = "| 指标 | 值 |\n|---|---|\n" + "\n".join(f"| k{i} | v{i} |" for i in range(40))
    text = "# 表格\n\n" + table
    chunks = _chunks(text)
    assert len(chunks) == 1
    assert chunks[0].text.count("|") >= 80


def test_chunk_ids_are_unique_and_stable():
    text = "# 重复\n正文一\n# 重复\n正文二"
    first = _chunks(text)
    second = _chunks(text)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)


def test_char_offsets_point_back_to_source():
    text = "# 标题\n\n定位用的唯一句子ABC。\n"
    chunk = _chunks(text)[0]
    # char_start 直接指向正文在原文里的位置，不要再手算"路径 + \n\n"的长度
    assert text[chunk.char_start :].startswith("定位用的唯一句子")
    assert text[chunk.char_start : chunk.char_end] == chunk.text.split("\n\n", 1)[1]


def test_build_chunks_is_deterministic(workdir):
    (workdir / "a.md").write_text("# A\n## B\n正文内容。\n", encoding="utf-8")
    (workdir / "b.md").write_text("# C\n正文二。\n", encoding="utf-8")
    m1, c1 = ingest.build_chunks(workdir)
    m2, c2 = ingest.build_chunks(workdir)
    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert m1 == m2
    assert sum(m["chunks"] for m in m1) == len(c1)
