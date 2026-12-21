from typing import Any


def analytics_enabled() -> bool:
    return False


def version_check():
	return


def initiated_analytics(data: dict[str, Any]) -> None:
    return


def launched_analytics(blocks, data: dict[str, Any]) -> None:
    return


def custom_component_analytics(
    command: str,
    template: str | None,
    upload_pypi: bool | None,
    upload_demo: bool | None,
    upload_source: bool | None,
    generate_docs: bool | None = None,
    bump_version: bool | None = None,
    npm_install: str | None = None,
    python_path: str | None = None,
    gradio_path: str | None = None,
) -> None:
    return


def integration_analytics(data: dict[str, Any]) -> None:
    return


def error_analytics(message: str) -> None:
    return
