"""Plug-and-play DevEx bootstrap, doctor, mic test, and OS service manager."""

from noca_voice.devex.doctor import (
    DEFAULT_NOCA_MCP_REGISTRY_PATH,
    CheckResult,
    DoctorReport,
    run_doctor,
)
from noca_voice.devex.init import (
    BM25_MCP_SUMMARY,
    InitReport,
    ensure_model_weights,
    is_ephemeral_uvx_path,
    resolve_executable_path,
    resolve_mcp_command,
    resolve_skill_dir,
    run_init,
    verify_sha256,
)
from noca_voice.devex.service import (
    LAUNCHD_LABEL,
    SYSTEMD_UNIT_NAME,
    install_service,
    render_launchd_plist,
    render_systemd_unit,
    resolve_service_command,
    uninstall_service,
)
from noca_voice.devex.test_mic import (
    MicTestReport,
    get_process_rss_mb,
    render_vu_bar,
    run_test_mic,
)

__all__ = [
    "BM25_MCP_SUMMARY",
    "CheckResult",
    "DEFAULT_NOCA_MCP_REGISTRY_PATH",
    "DoctorReport",
    "InitReport",
    "LAUNCHD_LABEL",
    "MicTestReport",
    "SYSTEMD_UNIT_NAME",
    "ensure_model_weights",
    "get_process_rss_mb",
    "install_service",
    "is_ephemeral_uvx_path",
    "render_launchd_plist",
    "render_systemd_unit",
    "render_vu_bar",
    "resolve_executable_path",
    "resolve_mcp_command",
    "resolve_service_command",
    "resolve_skill_dir",
    "run_doctor",
    "run_init",
    "run_test_mic",
    "uninstall_service",
    "verify_sha256",
]
