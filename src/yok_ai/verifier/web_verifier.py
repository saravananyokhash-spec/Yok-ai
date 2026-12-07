"""Generic static HTML/CSS/JS integration checks and optional bounded browser adapter."""

from html.parser import HTMLParser
import importlib.util
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from yok_ai.tools.security import WorkspacePathValidator, is_reparse_point
from yok_ai.tools.syntax import SyntaxStatus, validate_javascript_syntax
from yok_ai.verifier.javascript_verifier import run_javascript_syntax_verification
from yok_ai.verifier.types import CheckStatus

_EXTERNAL_SCHEMES: frozenset[str] = frozenset(
    {"http", "https", "data", "mailto", "tel", "javascript", "blob", "about"}
)
_INLINE_JS_CALL_RE = re.compile(r"^\s*([A-Za-z_$][\w$]*)\s*\(")
_GET_ELEM_BY_ID_RE = re.compile(r"document\.getElementById\s*\(\s*(['\"])([^'\"]+)\1\s*\)")
_QUERY_ID_RE = re.compile(r"document\.querySelector(?:All)?\s*\(\s*(['\"])#([A-Za-z0-9_\-:]+)\1\s*\)")
_DYNAMIC_ID_ASSIGN_RE = re.compile(
    r"(?:\.id\s*=\s*['\"]([A-Za-z0-9_\-:]+)['\"]|\.setAttribute\s*\(\s*['\"]id['\"]\s*,\s*['\"]([A-Za-z0-9_\-:]+)['\"]\s*\))"
)
_DECLARED_JS_FN_RE = re.compile(
    r"(?:\bfunction\s+([A-Za-z_$][\w$]*)\s*\(|\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)\s*=>|function\b)|\bwindow\.([A-Za-z_$][\w$]*)\s*=)"
)


class _WebAssetHTMLParser(HTMLParser):
    """HTMLParser collecting scripts, stylesheets, element IDs, and inline event handlers."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.has_html_tag: bool = False
        self.has_body_tag: bool = False
        self.script_srcs: List[Tuple[str, bool]] = []  # (src, is_module)
        self.stylesheet_hrefs: List[str] = []
        self.element_ids: List[str] = []
        self.inline_scripts: List[Tuple[int, str, bool]] = []  # (line, content, is_module)
        self.inline_event_calls: List[Tuple[int, str, str]] = []  # (line, attr, fn_name)
        self._in_inline_script: bool = False
        self._current_script_is_module: bool = False
        self._current_script_line: int = 1
        self._current_script_chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_low = tag.lower()
        attr_map: Dict[str, Optional[str]] = {k.lower(): v for k, v in attrs}
        line_no, _ = self.getpos()

        if tag_low == "html":
            self.has_html_tag = True
        elif tag_low == "body":
            self.has_body_tag = True

        elem_id = attr_map.get("id")
        if elem_id is not None and elem_id.strip():
            self.element_ids.append(elem_id.strip())

        if tag_low == "script":
            src = attr_map.get("src")
            script_type = (attr_map.get("type") or "").strip().lower()
            is_mod = script_type == "module"
            if src is not None and src.strip():
                self.script_srcs.append((src.strip(), is_mod))
            else:
                self._in_inline_script = True
                self._current_script_is_module = is_mod
                self._current_script_line = line_no
                self._current_script_chunks = []
        elif tag_low == "link":
            rel_val = (attr_map.get("rel") or "").strip().lower()
            href = attr_map.get("href")
            if href and href.strip() and "stylesheet" in rel_val.split():
                self.stylesheet_hrefs.append(href.strip())

        for attr_name, attr_val in attrs:
            low_attr = attr_name.lower()
            if low_attr.startswith("on") and attr_val:
                m = _INLINE_JS_CALL_RE.match(attr_val)
                if m:
                    self.inline_event_calls.append((line_no, low_attr, m.group(1)))

    def handle_data(self, data: str) -> None:
        if self._in_inline_script:
            self._current_script_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_inline_script:
            code = "".join(self._current_script_chunks)
            if code.strip():
                self.inline_scripts.append(
                    (self._current_script_line, code, self._current_script_is_module)
                )
            self._in_inline_script = False
            self._current_script_chunks = []


def is_external_or_virtual_url(raw_ref: str) -> bool:
    """Return True if URL points to an external network scheme or protocol-relative CDN."""
    trimmed = raw_ref.strip()
    if not trimmed or trimmed.startswith("#"):
        return True
    if trimmed.startswith("//"):
        return True
    parsed = urlparse(trimmed)
    return bool(parsed.scheme and parsed.scheme.lower() in _EXTERNAL_SCHEMES)


def _resolve_local_asset(
    html_file: Path,
    workspace_root: Path,
    validator: WorkspacePathValidator,
    raw_ref: str,
) -> Tuple[Optional[Path], Optional[str]]:
    """Strip query/fragment and validate a local HTML asset path safely within workspace."""
    parsed = urlparse(raw_ref.strip())
    clean_rel = parsed.path.lstrip("/") if parsed.path.startswith("/") else parsed.path
    if not clean_rel:
        return None, None

    if parsed.path.startswith("/"):
        candidate = workspace_root / clean_rel
    else:
        candidate = html_file.parent / clean_rel

    try:
        resolved = validator.validate_path(candidate, must_exist=False)
    except Exception as err:
        return None, f"Unsafe or escaping local asset reference '{raw_ref}': {err}"

    if is_reparse_point(resolved):
        return None, f"Local asset '{raw_ref}' targets an unsafe symlink/reparse point."
    if not resolved.exists() or not resolved.is_file():
        return None, f"Referenced local asset not found: '{raw_ref}'."
    return resolved, None


def run_web_static_verification(
    workspace_root: Path,
    html_rel_paths: List[str],
    js_rel_paths: Optional[List[str]] = None,
    *,
    js_timeout: float = 10.0,
) -> Tuple[CheckStatus, str, Dict[str, Any]]:
    """Verify static HTML asset links, inline/external JS syntax, and DOM consistency.

    Never executes remote scripts, never treats external URLs as missing local files,
    and explicitly records static-only verification caveats (never claiming browser execution).
    """
    if not html_rel_paths and not js_rel_paths:
        return (
            CheckStatus.SKIPPED,
            "No static HTML/CSS/JS files present.",
            {"errors": [], "warnings": [], "scope": "static_html_css_js"},
        )

    validator = WorkspacePathValidator(workspace_root)
    root = validator.workspace_root
    errors: List[str] = []
    warnings: List[str] = []
    unavailable_items: List[str] = []
    local_js_to_check: List[str] = list(js_rel_paths or [])
    checked_html: List[str] = []
    external_urls_ignored: List[str] = []

    all_html_ids: Set[str] = set()
    declared_js_functions: Set[str] = set()
    referenced_dom_ids: Set[str] = set()
    dynamic_created_ids: Set[str] = set()
    inline_handler_calls: List[Tuple[str, int, str, str]] = []

    for html_rel in sorted(set(html_rel_paths)):
        try:
            html_path = validator.validate_path(html_rel, must_exist=True, must_be_file=True)
            html_text = html_path.read_text(encoding="utf-8-sig")
        except Exception as err:
            errors.append(f"Failed to read HTML file '{html_rel}': {err}")
            continue

        checked_html.append(html_rel)
        if not html_text.strip():
            errors.append(f"HTML file '{html_rel}' is empty.")
            continue

        parser = _WebAssetHTMLParser()
        try:
            parser.feed(html_text)
            parser.close()
        except Exception as err:
            errors.append(f"HTML parsing error in '{html_rel}': {err}")
            continue

        if not parser.has_html_tag and not parser.has_body_tag:
            warnings.append(f"HTML file '{html_rel}' lacks standard <html>/<body> container tags.")

        seen_ids_in_file: Set[str] = set()
        for eid in parser.element_ids:
            if eid in seen_ids_in_file:
                warnings.append(f"Duplicate HTML element id='{eid}' found in '{html_rel}'.")
            seen_ids_in_file.add(eid)
            all_html_ids.add(eid)

        for src_ref, _is_mod in parser.script_srcs:
            if is_external_or_virtual_url(src_ref):
                external_urls_ignored.append(src_ref)
                continue
            resolved_asset, asset_err = _resolve_local_asset(html_path, root, validator, src_ref)
            if asset_err:
                errors.append(f"[{html_rel}] {asset_err}")
            elif resolved_asset is not None:
                try:
                    rel_js = resolved_asset.relative_to(root).as_posix()
                    if resolved_asset.suffix.lower() in {".js", ".mjs", ".cjs"}:
                        local_js_to_check.append(rel_js)
                except ValueError:
                    pass

        for href_ref in parser.stylesheet_hrefs:
            if is_external_or_virtual_url(href_ref):
                external_urls_ignored.append(href_ref)
                continue
            _, css_err = _resolve_local_asset(html_path, root, validator, href_ref)
            if css_err:
                errors.append(f"[{html_rel}] {css_err}")

        for line_no, code, is_mod in parser.inline_scripts:
            synthetic = f"{html_rel}.inline_{line_no}.{'mjs' if is_mod else 'js'}"
            syn_res = validate_javascript_syntax(
                root / synthetic,
                code,
                workspace_root=root,
                timeout=js_timeout,
            )
            if syn_res.status == SyntaxStatus.INVALID:
                errors.append(
                    syn_res.error_message or f"Inline script syntax error in '{html_rel}:{line_no}'."
                )
            elif syn_res.status == SyntaxStatus.UNAVAILABLE:
                unavailable_items.append(f"{html_rel}:inline_script@{line_no}")
            _collect_js_static_signals(
                code, declared_js_functions, referenced_dom_ids, dynamic_created_ids
            )

        for line_no, attr_name, fn_name in parser.inline_event_calls:
            inline_handler_calls.append((html_rel, line_no, attr_name, fn_name))

    # Validate local JS files if present
    js_status, js_summary, js_meta = run_javascript_syntax_verification(
        root, sorted(set(local_js_to_check)), timeout=js_timeout
    )
    if js_status == CheckStatus.FAILED:
        errors.extend(js_meta.get("errors", []))
    elif js_status == CheckStatus.UNAVAILABLE:
        unavailable_items.extend(js_meta.get("unavailable_files", []))

    for js_rel in sorted(set(local_js_to_check)):
        try:
            js_file = validator.validate_path(js_rel, must_exist=True, must_be_file=True)
            js_text = js_file.read_text(encoding="utf-8-sig")
            _collect_js_static_signals(
                js_text, declared_js_functions, referenced_dom_ids, dynamic_created_ids
            )
        except Exception:
            pass

    if checked_html:
        for dom_id in sorted(referenced_dom_ids):
            if dom_id not in all_html_ids and dom_id not in dynamic_created_ids:
                warnings.append(
                    f"Static DOM lookup references id='{dom_id}', which was not found in inspected HTML files."
                )
        for html_rel, line_no, attr_name, fn_name in inline_handler_calls:
            if fn_name not in declared_js_functions:
                warnings.append(
                    f"[{html_rel}:{line_no}] Inline handler {attr_name} calls '{fn_name}(...)', "
                    "which was not statically resolved in inspected JS scripts."
                )

    caveat = (
        "Static HTML/CSS/JS asset and syntax checks only; live browser rendering, DOM events, "
        "and interactive button functionality were NOT executed."
    )
    meta: Dict[str, Any] = {
        "scope": "static_html_css_js",
        "checked_html": checked_html,
        "checked_js": sorted(set(local_js_to_check)),
        "external_urls_ignored": sorted(set(external_urls_ignored)),
        "errors": errors,
        "warnings": warnings,
        "unavailable": unavailable_items,
        "caveat": caveat,
        "browser_functionality_verified": False,
    }

    if errors:
        return (
            CheckStatus.FAILED,
            f"Static web verification failed ({len(errors)} error(s)): " + " | ".join(errors[:5]),
            meta,
        )

    if unavailable_items and local_js_to_check:
        return (
            CheckStatus.UNAVAILABLE,
            "Static HTML asset checks passed, but JavaScript syntax verification was UNAVAILABLE "
            "(missing 'node' runtime). " + caveat,
            meta,
        )

    return (
        CheckStatus.PASSED,
        f"Static web integration & asset check passed ({len(checked_html)} HTML, "
        f"{len(set(local_js_to_check))} JS file(s), {len(warnings)} static warning(s)). {caveat}",
        meta,
    )


def _collect_js_static_signals(
    js_code: str,
    declared_fns: Set[str],
    referenced_ids: Set[str],
    dynamic_ids: Set[str],
) -> None:
    """Collect declared function names, static DOM ID lookups, and dynamic ID creation."""
    for m in _DECLARED_JS_FN_RE.finditer(js_code):
        fn = m.group(1) or m.group(2) or m.group(3)
        if fn:
            declared_fns.add(fn)
    for m in _GET_ELEM_BY_ID_RE.finditer(js_code):
        referenced_ids.add(m.group(2))
    for m in _QUERY_ID_RE.finditer(js_code):
        referenced_ids.add(m.group(2))
    for m in _DYNAMIC_ID_ASSIGN_RE.finditer(js_code):
        dyn = m.group(1) or m.group(2)
        if dyn:
            dynamic_ids.add(dyn)


def detect_browser_runtime(
    probe_fn: Optional[Callable[[], Optional[str]]] = None,
) -> Tuple[bool, Optional[str], str]:
    """Detect whether a supported headless browser verification runtime is available without downloading anything."""
    if probe_fn is not None:
        detected = probe_fn()
        if detected:
            return True, detected, f"Browser automation runtime available: {detected}"
        return False, None, "Browser verification runtime is unavailable (probe returned None)."

    if importlib.util.find_spec("playwright") is not None:
        return True, "playwright", "Playwright browser runtime available."
    if importlib.util.find_spec("selenium") is not None:
        return True, "selenium", "Selenium browser runtime available."
    return (
        False,
        None,
        "No supported Python headless browser automation runtime (playwright/selenium) is installed.",
    )


def run_optional_browser_verification(
    workspace_root: Path,
    html_files: List[str],
    *,
    authorized: bool = False,
    enabled: bool = False,
    probe_fn: Optional[Callable[[], Optional[str]]] = None,
    runner_fn: Optional[Callable[[Path, Path, List[str]], Tuple[bool, str]]] = None,
) -> Tuple[CheckStatus, str, Dict[str, Any]]:
    """Bounded optional browser verification adapter respecting authorization and temp cleanup."""
    if not enabled:
        available, runtime_name, avail_msg = detect_browser_runtime(probe_fn=probe_fn)
        status = CheckStatus.UNAVAILABLE if not available else CheckStatus.SKIPPED
        return (
            status,
            f"Browser verification not run ({avail_msg} Interactive UI/DOM behavior remains unverified).",
            {
                "runtime_available": available,
                "runtime": runtime_name,
                "browser_functionality_verified": False,
            },
        )

    available, runtime_name, avail_msg = detect_browser_runtime(probe_fn=probe_fn)
    if not available:
        return (
            CheckStatus.UNAVAILABLE,
            f"Browser verification unavailable: {avail_msg}",
            {
                "runtime_available": False,
                "runtime": None,
                "browser_functionality_verified": False,
            },
        )

    if not authorized:
        return (
            CheckStatus.SKIPPED,
            "Browser verification requires explicit authorization before launching browser processes.",
            {
                "runtime_available": True,
                "runtime": runtime_name,
                "authorization_required": True,
                "browser_functionality_verified": False,
            },
        )

    temp_profile = Path(tempfile.mkdtemp(prefix="yok_browser_verify_"))
    try:
        if runner_fn is not None:
            ok, msg = runner_fn(workspace_root, temp_profile, list(html_files))
            return (
                CheckStatus.PASSED if ok else CheckStatus.FAILED,
                msg,
                {
                    "runtime_available": True,
                    "runtime": runtime_name,
                    "browser_functionality_verified": ok,
                },
            )
        return (
            CheckStatus.UNAVAILABLE,
            "Browser runtime detected, but no bounded task browser check runner is configured for automatic execution.",
            {
                "runtime_available": True,
                "runtime": runtime_name,
                "browser_functionality_verified": False,
            },
        )
    finally:
        shutil.rmtree(temp_profile, ignore_errors=True)
