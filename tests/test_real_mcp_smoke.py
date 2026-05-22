import os
from pathlib import Path

import pytest

from tool_rot.mcp_reports import generate_official_mcp_reports


@pytest.mark.asyncio
async def test_real_filesystem_mcp_smoke_report(tmp_path):
    if os.environ.get("RUN_REAL_MCP_SMOKE") != "1":
        pytest.skip("Set RUN_REAL_MCP_SMOKE=1 to run npm-backed MCP smoke tests")

    summary = await generate_official_mcp_reports(
        tmp_path,
        selected_servers=["filesystem"],
        include_combined=False,
    )

    assert summary[0]["direct_tools"] >= 10
    assert summary[0]["tool_rot_tools"] < summary[0]["direct_tools"]
    assert (Path(tmp_path) / "filesystem-mcp-savings.json").exists()
