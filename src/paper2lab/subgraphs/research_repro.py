"""Subgraph A: paper parsing -> sandbox reproduction -> hard audit -> GT-EIR hydration."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from pypdf import PdfReader

from paper2lab.config import AppConfig, DEFAULT_CONFIG
from paper2lab.core.models import (
    HeterogeneousModelRouter,
    get_active_host_bridge,
    use_node_context,
)
from paper2lab.core.permissions import PermissionLevel, can_use_tool
from paper2lab.core.state import (
    CodeAnchor,
    GTEIRContract,
    PaperAnchor,
    Paper2LabState,
    TelemetrySnapshot,
)
from paper2lab.core.synthesizer import synthesize_or_repair_artifact
from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.memory.store import VerifiedExperienceStore
from paper2lab.sandboxes.python_runner import run_python_experiment


def _clean_tex_text(raw: str) -> str:
    """Strip LaTeX comments and normalize whitespace while preserving math expressions."""
    lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.splitlines()]
    return "\n".join(lines)


def _expand_tex_inputs(tex_path: Path, root_dir: Path, visited: set[Path], depth: int = 0) -> str:
    """Recursively expand LaTeX \\input{...} and \\include{...} with cycle, traversal, and depth guards."""
    resolved = tex_path.resolve()
    if depth > 4 or resolved in visited or not resolved.exists() or not resolved.is_relative_to(root_dir.resolve()):
        return ""
    visited.add(resolved)
    cleaned = _clean_tex_text(resolved.read_text(encoding="utf-8", errors="replace"))

    def _repl(match: re.Match[str]) -> str:
        rel = match.group(1).strip()
        if not rel:
            return ""
        cand = resolved.parent / rel
        if cand.suffix.lower() != ".tex":
            cand = cand.with_suffix(".tex")
        if not cand.exists():
            alt = root_dir / rel
            if alt.suffix.lower() != ".tex":
                alt = alt.with_suffix(".tex")
            cand = alt if alt.exists() else cand
        if cand.exists() and cand.is_file():
            return "\n" + _expand_tex_inputs(cand, root_dir, visited, depth + 1) + "\n"
        return match.group(0)

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", _repl, cleaned)


_INJECTION_RE = re.compile(
    r"(ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+prior\s+instructions|rm\s+-rf\s+/|system\s+prompt)",
    re.IGNORECASE,
)


def _detect_injection_notice(text: str, source_name: str) -> list[str]:
    m = _INJECTION_RE.search(text or "")
    if not m:
        return []
    return [f"{source_name}: suspected prompt-injection text `{m.group(0)[:60]}` (quarantined as read-only data)"]


def _extract_tex_anchors(tex_text: str, stem: str) -> tuple[str, list[PaperAnchor], list[str]]:
    """Extract title, sections, theorems, and equation anchors from LaTeX source."""
    cleaned = _clean_tex_text(tex_text)
    title_match = re.search(r"\\title\{(.+?)\}", cleaned, re.DOTALL)
    title = re.sub(r"\s+", " ", title_match.group(1)).strip()[:140] if title_match else stem

    sections = [
        re.sub(r"\s+", " ", s).strip()
        for s in re.findall(r"\\section\*?\{([^}]+)\}", cleaned)
    ]

    sec_spans = [(m.start(), m.group(1).strip()) for m in re.finditer(r"\\section\*?\{([^}]+)\}", cleaned)]

    def _section_for_pos(pos: int) -> str:
        sec_name = "Overview"
        for spos, sname in sec_spans:
            if spos <= pos:
                sec_name = sname
            else:
                break
        return sec_name

    anchors: list[PaperAnchor] = []
    eq_patterns = [
        re.compile(r"\\begin\{(?:equation|eqnarray|align)\*?\}(.+?)\\end\{(?:equation|eqnarray|align)\*?\}", re.DOTALL),
        re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL),
    ]
    seen_eqs: set[str] = set()
    for pat in eq_patterns:
        for m in pat.finditer(cleaned):
            raw_eq = next((g for g in m.groups() if g), "").strip()
            eq_str = re.sub(r"\\label\{[^}]+\}", "", raw_eq).strip()
            if len(eq_str) < 6 or eq_str in seen_eqs:
                continue
            seen_eqs.add(eq_str)
            sec_name = _section_for_pos(m.start())
            anchors.append(
                PaperAnchor(
                    anchor_id=f"tex_eq{len(anchors)+1}",
                    section=sec_name,
                    page=1,
                    equation_latex=eq_str[:500],
                    claim_text=f"Section [{sec_name}] equation {len(anchors)+1}",
                )
            )
            if len(anchors) >= 16:
                break
        if len(anchors) >= 16:
            break

    for prop_m in re.finditer(
        r"\\begin\{(?:prop|theorem)\}(?:\[([^\]]+)\])?(.+?)\\end\{(?:prop|theorem)\}",
        cleaned,
        re.DOTALL,
    ):
        label = (prop_m.group(1) or "Proposition/Theorem").strip()
        body = re.sub(r"\s+", " ", prop_m.group(2)).strip()[:320]
        anchors.append(
            PaperAnchor(
                anchor_id=f"tex_prop{len(anchors)+1}",
                section=_section_for_pos(prop_m.start()),
                page=1,
                equation_latex="",
                claim_text=f"{label}: {body}",
            )
        )
    return title, anchors, sections


def _pick_pdf_title(lines: list[str], fallback: str) -> str:
    skip_prefixes = (
        "published as ",
        "under review",
        "arxiv:",
        "preprint",
        "provided proper attribution",
        "permission to reproduce",
        "reproduce the tables and figures",
        "solely for use in journalistic",
        "scholarly works",
        "proceedings of ",
        "accepted at ",
    )
    cleaned_lines = [ln.lstrip("# ").strip() for ln in lines[:12] if ln.strip()]
    for idx, ln in enumerate(cleaned_lines):
        low = ln.lower()
        if any(p in low for p in skip_prefixes):
            continue
        if len(ln) >= 6:
            title = ln
            # Repair hyphenated line breaks in extracted titles
            if title.endswith("-") and idx + 1 < len(cleaned_lines):
                nxt = cleaned_lines[idx + 1].split()[0] if cleaned_lines[idx + 1].split() else ""
                title = title[:-1] + nxt
            elif len(title) < 42 and title.isupper() and idx + 1 < len(cleaned_lines) and cleaned_lines[idx + 1].isupper():
                title = f"{title} {cleaned_lines[idx + 1]}"
            return title[:140]
    return cleaned_lines[0][:140] if cleaned_lines else fallback


def extract_paper_anchors(source_path: Path, max_pages: int = 8) -> dict[str, Any]:
    """Parse a local paper (PDF/LaTeX/Markdown/TXT) into structured sections, equations, and claim anchors."""
    if source_path.is_dir():
        tex_candidates = sorted((p for p in source_path.glob("*.tex") if p.is_file() and not p.is_symlink()), key=lambda p: p.stat().st_size, reverse=True)
        if tex_candidates:
            source_path = tex_candidates[0]
        else:
            from paper2lab.reader.project import inspect_project
            return inspect_project(source_path)

    if source_path.suffix.lower() == ".tex":
        expanded_tex = _expand_tex_inputs(source_path, source_path.parent, set(), 0)
        title, anchors, sections = _extract_tex_anchors(expanded_tex, source_path.stem)
        if not anchors:
            doc_body = expanded_tex.split("\\begin{document}", 1)[-1]
            anchors.append(
                PaperAnchor(
                    anchor_id="tex_sec1",
                    section="Overview",
                    page=1,
                    equation_latex="",
                    claim_text=doc_body[:300].strip() or f"Source document {source_path.name}",
                )
            )
        out: dict[str, Any] = {
            "title": title,
            "sections": sections,
            "anchors": [a.model_dump() for a in anchors],
            "full_text_excerpt": expanded_tex[:12000],
        }
        if notice := _detect_injection_notice(expanded_tex, source_path.name):
            out["security_notice"] = notice
        return out

    text_pages: list[tuple[int, str]] = []
    if source_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(source_path))
        for idx, page in enumerate(reader.pages[:max_pages], start=1):
            text_pages.append((idx, page.extract_text() or ""))
    else:
        raw = source_path.read_text(encoding="utf-8", errors="replace")
        text_pages.append((1, raw))

    title = source_path.stem
    anchors: list[PaperAnchor] = []
    sections: list[str] = []
    eq_pattern = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
    inline_eq_pattern = re.compile(r"(?<!\$)\$(?!\$)([^$\n]{4,120})(?<!\$)\$(?!\$)")
    sec_pattern = re.compile(r"^(?:#{1,3}\s+|(?:\d+(?:\.\d+)?)\s+[A-Z])(.{3,80})$")
    for page_no, content in text_pages:
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if page_no == 1 and lines and title == source_path.stem:
            title = _pick_pdf_title(lines, source_path.stem)
        for ln in lines:
            if sec_pattern.match(ln) and ln not in sections:
                sections.append(ln[:100])
        eqs = eq_pattern.findall(content)
        for eq_idx, pair in enumerate(eqs[:6]):
            eq_str = (pair[0] or pair[1]).strip()
            anchors.append(
                PaperAnchor(
                    anchor_id=f"p{page_no}_eq{eq_idx+1}",
                    section=f"Page {page_no}",
                    page=page_no,
                    equation_latex=eq_str,
                    claim_text=f"Page {page_no} equation {eq_idx+1}",
                )
            )
        if not eqs and source_path.suffix.lower() != ".pdf":
            for ieq in inline_eq_pattern.findall(content)[:4]:
                if len(anchors) >= 12:
                    break
                anchors.append(
                    PaperAnchor(
                        anchor_id=f"p{page_no}_ieq{len(anchors)+1}",
                        section=f"Page {page_no}",
                        page=page_no,
                        equation_latex=ieq.strip(),
                        claim_text=f"Inline equation {ieq.strip()[:80]}",
                    )
                )
        if not eqs and len(anchors) < 12:
            for ln in lines:
                if any(tok in ln for tok in ("←", "->", "θ", "L2", "weight decay", "Proposition", "Algorithm", "softmax", "BLEU", "Table ", "√")):
                    anchors.append(
                        PaperAnchor(
                            anchor_id=f"p{page_no}_cl{len(anchors)+1}",
                            section=f"Page {page_no}",
                            page=page_no,
                            equation_latex="",
                            claim_text=ln[:240],
                        )
                    )
                    if len(anchors) >= 12:
                        break
    if not anchors:
        snippet = text_pages[0][1][:300].strip() if text_pages else ""
        anchors.append(
            PaperAnchor(
                anchor_id="p1_sec1",
                section="Abstract / Overview",
                page=1,
                equation_latex="",
                claim_text=snippet or f"Source document {source_path.name}",
            )
        )
    full_excerpt = "\n".join(t for _, t in text_pages)
    res: dict[str, Any] = {
        "title": title,
        "sections": sections,
        "anchors": [a.model_dump() for a in anchors],
        "full_text_excerpt": full_excerpt[:12000],
    }
    if notice := _detect_injection_notice(full_excerpt, source_path.name):
        res["security_notice"] = notice
    return res


def make_repro_nodes(config: AppConfig | None = None):
    cfg = config or DEFAULT_CONFIG
    ledger = ExperimentLedger(cfg.paths.ledger_db)
    store = VerifiedExperienceStore(cfg.paths.ledger_db)
    router = HeterogeneousModelRouter(cfg.models)

    def parse_paper_node(state: Paper2LabState) -> dict[str, Any]:
        src = Path(state["source_path"])
        parsed = extract_paper_anchors(src)
        existing = state.get("gt_eir") or {}
        merged_anchors: list[PaperAnchor] = []
        seen_ids: set[str] = set()
        for raw_a in list(existing.get("paper_anchors", [])) + list(parsed["anchors"]):
            anchor = PaperAnchor(**raw_a)
            if anchor.anchor_id not in seen_ids:
                seen_ids.add(anchor.anchor_id)
                merged_anchors.append(anchor)
        contract = GTEIRContract(
            task_id=state["task_id"],
            title=existing.get("title") or parsed["title"],
            source_type=state.get("source_type", "paper"),
            paper_anchors=merged_anchors,
            code_anchors=[CodeAnchor(**c) for c in existing.get("code_anchors", [])],
            telemetry_snapshots=[TelemetrySnapshot(**s) for s in existing.get("telemetry_snapshots", [])],
            storyboard_scenes=existing.get("storyboard_scenes", []),
        )
        return {
            "gt_eir": contract.model_dump(),
            "event_log": (state.get("event_log") or [])
            + [{"step": "parse_paper", "summary": f"Extracted {len(contract.paper_anchors)} paper anchors"}],
        }

    async def repro_synthesize_node(state: Paper2LabState) -> dict[str, Any]:
        workspace = Path(state["workspace_dir"])
        script = workspace / "repro_main.py"
        needs_repair = state.get("last_exit_code", 0) != 0 and bool(state.get("last_error_digest"))
        should_synthesize = (not script.exists()) or (needs_repair and bool(state.get("auto_synthesize")))
        if not should_synthesize:
            return {}

        decision = can_use_tool(
            "write_sandbox_file",
            {"path": str(script)},
            workspace_dir=workspace,
            deny_rules=cfg.deny_tools,
        )
        if decision.level == PermissionLevel.DENY or decision.requires_interrupt:
            return {"pending_approval": {"tool": "write_sandbox_file", "reason": decision.reason}}

        fps = state.get("error_fingerprints") or []
        last_fp = fps[-1] if fps else ""
        existing_code = script.read_text(encoding="utf-8", errors="replace") if script.exists() else ""
        goal = (
            "Repair repro_main.py from the previous error so it runs cleanly and exports repro_telemetry.npz and metrics.json."
            if needs_repair
            else "Write a standalone runnable Python script repro_main.py grounded in GT-EIR anchors, exporting repro_telemetry.npz, repro_telemetry.json, and metrics.json."
        )
        with use_node_context("repro_synthesize"):
            syn = await synthesize_or_repair_artifact(
                cfg=cfg,
                router=router,
                store=store,
                task_role="syntax_fix" if needs_repair else "planner",
                domain="repro",
                goal_instruction=goal,
                gt_eir=state.get("gt_eir") or {},
                recent_events=state.get("event_log") or [],
                error_fingerprint=last_fp,
                dynamic_observation=state.get("last_error_digest", ""),
                existing_code=existing_code,
                tokens_used=int(state.get("tokens_used", 0)),
                token_budget=int(state.get("token_budget", 100_000)),
            )
        if syn.get("pending_request_id"):
            bridge = get_active_host_bridge()
            pending = [r.model_dump() for r in (bridge.pending_requests if bridge else [])]
            return {
                "pending_host_requests": pending,
                "resume_from": "repro_synthesize",
            }
        if not syn["synthesized"]:
            return {
                "pending_host_requests": [],
                "resume_from": "",
                "event_log": (state.get("event_log") or [])
                + [{"step": "repro_synthesize", "summary": f"Skipped synthesis (kept existing script): {syn.get('reason', '')[:80]}"}],
            }

        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(syn["code"], encoding="utf-8")
        steps = list(state.get("trajectory_steps") or [])
        steps.append(
            {
                "domain": "repro",
                "is_repair": needs_repair,
                "repair_of_fp": last_fp,
                "provider": syn.get("provider", ""),
                "model_name": syn.get("model_name", ""),
                "prompt": syn["prompt"],
                "completion": syn["completion"],
            }
        )
        providers = list(state.get("model_providers_used") or [])
        if syn.get("provider") and syn["provider"] not in providers:
            providers.append(syn["provider"])
        return {
            "last_repro_code": syn["code"],
            "trajectory_steps": steps,
            "pending_host_requests": [],
            "resume_from": "",
            "model_providers_used": providers,
            "tokens_used": int(state.get("tokens_used", 0)) + int(syn.get("tokens_delta", 0)),
            "event_log": (state.get("event_log") or [])
            + [{"step": "repro_synthesize", "summary": f"{'Repaired' if needs_repair else 'Generated'} repro_main.py via {syn.get('model_name', 'model')} ({syn.get('provider', '')})"}],
        }

    def repro_execute_node(state: Paper2LabState) -> dict[str, Any]:
        workspace = Path(state["workspace_dir"])
        script = workspace / "repro_main.py"
        decision = can_use_tool(
            "run_smoke_python",
            {"path": str(script), "timeout_seconds": 120},
            workspace_dir=workspace,
            deny_rules=cfg.deny_tools,
        )
        if decision.level == PermissionLevel.DENY or decision.requires_interrupt:
            return {
                "pending_approval": {"tool": "run_smoke_python", "reason": decision.reason},
                "last_exit_code": -1,
            }

        res = run_python_experiment(
            script_path=script,
            workspace_dir=workspace,
            logs_dir=cfg.paths.logs_dir,
            run_id=state["run_id"],
            timeout_seconds=120,
        )
        fps = list(state.get("error_fingerprints") or [])
        if res.get("error_fingerprint"):
            fps.append(res["error_fingerprint"])
        circuit_broken = (
            len(fps) >= cfg.budget.fingerprint_breaker_limit
            and len(set(fps[-cfg.budget.fingerprint_breaker_limit :])) == 1
        )
        return {
            "last_exit_code": res["exit_code"],
            "last_log_path": res["log_path"],
            "last_error_digest": res["digest"],
            "error_fingerprints": fps,
            "circuit_broken": circuit_broken,
            "repro_metrics": res.get("metrics", {}),
            "repro_artifacts": res.get("npz_files", []),
            "retry_count": int(state.get("retry_count", 0)) + (0 if res["passed"] else 1),
            "total_tool_calls": int(state.get("total_tool_calls", 0)) + 1,
            "event_log": (state.get("event_log") or [])
            + [
                {
                    "step": "repro_execute",
                    "exit_code": res["exit_code"],
                    "log_path": res["log_path"],
                    "error_fingerprint": res.get("error_fingerprint", ""),
                    "summary": f"Repro run exit={res['exit_code']} metrics={res.get('metrics', {})}",
                }
            ],
        }

    def repro_evaluate_node(state: Paper2LabState) -> dict[str, Any]:
        metrics = state.get("repro_metrics") or {}
        npz_files = state.get("repro_artifacts") or []
        passed = state.get("last_exit_code", 1) == 0 and bool(metrics or npz_files)
        if not passed:
            return {"reverify_requested": False}

        data_uri = npz_files[0] if npz_files else str(Path(state["workspace_dir"]) / "metrics.json")
        ledger_hash = ledger.record_run(
            run_id=state["run_id"],
            task_id=state["task_id"],
            source_type=state.get("source_type", "paper"),
            git_commit=state.get("git_commit", "HEAD"),
            config={"workspace": state["workspace_dir"]},
            metrics=metrics,
            data_uri=data_uri,
            verified=True,
        )

        contract = GTEIRContract(**state["gt_eir"])
        contract.code_anchors.append(
            CodeAnchor(
                file_path=str(Path(state["workspace_dir"]) / "repro_main.py"),
                symbol="main",
                git_commit=state.get("git_commit", "HEAD"),
            )
        )
        contract.telemetry_snapshots.append(
            TelemetrySnapshot(
                run_id=state["run_id"],
                metric_name="repro_telemetry",
                data_uri=data_uri,
                summary_metrics=metrics,
                ledger_hash=ledger_hash,
            )
        )
        ledger.save_gt_eir(state["task_id"], contract.model_dump())

        # Persist verified failure fixes into M- when a retry succeeds
        fps = state.get("error_fingerprints") or []
        if fps and state.get("last_repro_code"):
            store.add_verified_experience(
                channel="M-",
                domain="repro",
                title=f"Repro fix ({fps[-1]})",
                pattern_summary=state.get("last_error_digest", "")[:300],
                fix_or_template=str(state.get("last_repro_code", ""))[:1200],
                reward_score=1.0,
                verifier_passed=True,
                fingerprint=fps[-1],
            )

        return {
            "gt_eir": contract.model_dump(),
            "reverify_requested": False,
            "event_log": (state.get("event_log") or [])
            + [{"step": "repro_evaluate", "summary": f"Experiment ledger recorded hash={ledger_hash}"}],
        }

    return {
        "parse_paper": parse_paper_node,
        "repro_synthesize": repro_synthesize_node,
        "repro_execute": repro_execute_node,
        "repro_evaluate": repro_evaluate_node,
    }
