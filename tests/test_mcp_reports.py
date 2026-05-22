from tool_rot.mcp_reports import estimate_tokens


def test_estimate_tokens_uses_minified_json_size():
    assert estimate_tokens({"name": "x"}) == 3
    assert estimate_tokens({"description": "a" * 100}) > estimate_tokens({"name": "x"})
