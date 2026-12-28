"""Bounded, read-only repository evidence. Do not import or run target code."""
from pathlib import Path
import re


_INJECTION_RE = re.compile(
    r"(ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+prior\s+instructions|rm\s+-rf\s+/|system\s+prompt)",
    re.IGNORECASE,
)
_BADGE_OR_IMG_RE = re.compile(r"^\s*(?:<img\b|!\[|\[!\[|<a\s+href=[^>]*><img\b)", re.IGNORECASE)
_CODE_SUFFIXES = (".py", ".js", ".ts", ".rs", ".go", ".cpp")


def inspect_project(root: Path) -> dict:
    files = sorted(p for p in root.iterdir() if not p.is_symlink() and p.is_file())
    docs = [p for p in files if p.name.lower() in ("readme", "readme.md", "readme.rst")]
    configs = [p for p in files if p.name in ("pyproject.toml", "package.json", "Cargo.toml", "go.mod")]
    code = [p for p in files if p.suffix in _CODE_SUFFIXES]
    seen_code = {p.resolve() for p in code}
    # Scan conventional source dirs first, then sample top-level subdirectories cleanly
    priority_dirs = [root / n for n in ("src", "app", "lib") if (root / n).is_dir() and not (root / n).is_symlink()]
    other_dirs = sorted(
        d for d in root.iterdir()
        if d.is_dir() and not d.is_symlink() and not d.name.startswith(".")
        and d not in priority_dirs and d.name not in ("node_modules", "venv", ".venv", "__pycache__", "build", "dist", "tests", "test")
    )
    for base in priority_dirs + other_dirs:
        if len(code) >= 80:
            break
        for pattern in ("*.*", "*/*.*", "*/*/*.*"):
            for path in sorted(base.glob(pattern)):
                if (path.suffix in _CODE_SUFFIXES
                        and path.resolve().is_relative_to(root.resolve()) and path.is_file()
                        and not path.is_symlink() and path.resolve() not in seen_code):
                    code.append(path)
                    seen_code.add(path.resolve())
                if len(code) >= 80:
                    break
            if len(code) >= 80:
                break

    anchors, excerpts = [], []
    injection_hits: list[str] = []
    for path in docs[:1] + configs + code[:80]:
        rel = path.relative_to(root).as_posix()
        with path.open("rb") as f:
            raw_text = f.read(48000).decode("utf-8", "replace")
        lines = raw_text.splitlines()
        if path in docs:
            excerpts.append("\n".join(lines)[:6000])
            if m := _INJECTION_RE.search(raw_text):
                injection_hits.append(f"{rel}: suspected prompt-injection text `{m.group(0)[:60]}` (quarantined as read-only data)")
        count = 0
        for n, line in enumerate(lines, 1):
            stripped = line.strip()
            if path in docs:
                if not stripped or _BADGE_OR_IMG_RE.match(stripped):
                    continue
                match = stripped.startswith("#") or (n < 20 and len(stripped) > 35 and not stripped.startswith("<"))
            elif path in configs:
                match = re.search(r'scripts|main|bin"|\s*=\s*".+:\w+"', line)
            else:
                match = re.search(r'^\s*(?:export |pub |async )*(?:def |class |function |fn |func |int main|if __name__)', line)
            if match:
                anchors.append(dict(anchor_id=f"repo_{len(anchors)+1}", section=f"{rel}#L{n}",
                                    page=None, equation_latex="", claim_text=stripped[:220]))
                count += 1
            if count >= 5 or len(anchors) >= 64:
                break
        if len(anchors) >= 64:
            break
    if not anchors:
        raise ValueError("No traceable entrypoint found; provide a README or source file")
    out = dict(title=root.name, sections=[a["section"] for a in anchors], anchors=anchors,
               full_text_excerpt="\n".join(excerpts), scope="Static sample only. No execution.")
    if injection_hits:
        out["security_notice"] = injection_hits
    return out
