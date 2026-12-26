"""Historical panel generator retained for archive checks and regression fixtures.

New molecular searches enter experiment_agent.run_agent through the shared registry.
"""

from __future__ import annotations

from pathlib import Path

from .chemistry import apply_edit, canonical
from .codex_harness import run_codex
from .docking import dock, pocket_context
from .harness_stages import arguments, candidate_tool, edit_options, ids
from .models import Edit, load_task
from .openai_api import ModelError
from .session import MolecularSession
from .utils import write_json

CONTROLS = ("F@25", "F@24", "Me@24", "Cl@17", "F@9", "Me@9")
INSTRUCTIONS = """
This task has a restricted edit menu, overriding generic advice on changing parents.
Use only initial (c0000) as parent. Read allowed_edits rows using edit_columns from
inspect_ligand(initial). Every menu item has operation attach.
This preset has no reference or assay lookups. Leave evidence_ids empty. Tool call numbers
from get_task_state and inspect_ligand are not evidence IDs.
The menu contains single attachments that survived a fixed-parent UFF geometry screen on
three predicted CRBN-LWK-YY1 poses. Use the zero-based atom_index exactly as shown.
For example Cl@17 means atom_index=16. Do not infer a site from the fragment name.
Refer to the exact allowed_edits name when explaining each choice.
In batches of two, cover all listed controls first. Then choose unused alternatives
for the remaining slots, including at least one different substituent at map 24 if available.
Use the distances and cross-pose support to inform the choices. Explicitly call edit_ligand
then evaluate_candidate once for EACH returned pending ID, including controls.
Complete every batch before submission, even if an early candidate meets the binary threshold.
Use the full edit budget. Each evaluation here is a CRBN-only docking diagnostic.
Submit the best binary score after checking the geometry and the assay. A separate
Boltz-2 comparison will test every successful edit against the parent for YY1 contact.
Do not interpret the binary submission as a ternary result.
"""


def menu_key(edit):
    return edit.operation, edit.atom_index, edit.fragment_smiles


class GlueSession(MolecularSession):
    """Domain-specific checks around the original state, ledger, edits and Vina evaluator."""

    def __init__(self, task, output, method, menu):
        self.menu = {
            menu_key(Edit.model_validate(row["edit"])): row for row in menu if row["allowed"]
        }
        if not self.menu:
            raise ValueError("No eligible single substitutions")
        allowed = [row for row in menu if row["allowed"]]
        if (
            len(self.menu) != len(allowed)
            or len({row["smiles"] for row in allowed}) != len(allowed)
            or len({row["name"] for row in allowed}) != len(allowed)
        ):
            raise ValueError("Repeated eligible edit, site label or product")
        parent = canonical(task.initial_ligand.smiles)
        for row in allowed:
            edit = Edit.model_validate(row["edit"])
            if (
                edit.operation != "attach"
                or edit.atom_index + 1 != row["site"]
                or not row["name"].endswith("@" + str(row["site"]))
                or apply_edit(parent, edit) != row["smiles"]
            ):
                raise ValueError("Inconsistent panel site or product")
        super().__init__(task, output, method, 2026, dock, pocket_context)
        write_json(self.output / "prescreen.json", menu)

    def choices(self):
        return [row for row in self.menu.values() if row["smiles"] not in self.seen]

    def edits_remaining(self):
        return (
            self.steps < self.task.budget.max_steps
            and not self.budget_reason()
            and bool(self.choices())
        )

    def batch(self):
        """All eligible controls precede extensions. Do not charge extra partial batches."""
        options = self.choices()
        budget = self.task.budget
        count = min(
            len(options),
            budget.candidates_per_step,
            budget.max_proposals - self.proposals,
            budget.max_docking_evaluations - self.calls,
        )
        controls = [r for r in options if r["name"] in CONTROLS]
        if len(controls) >= count:
            options = controls
        return options, count

    def required_extensions(self, options, count):
        """Reserve a map-24 comparison if the final batch still has a free slot."""
        if self.method != "codex" or self.steps + 1 != self.task.budget.max_steps:
            return []
        if sum(r["name"] in CONTROLS for r in options) >= count:
            return []
        variants = [r for r in self.menu.values() if r["site"] == 24 and r["name"] not in CONTROLS]
        return [] if any(r["smiles"] in self.seen for r in variants) else variants

    def panel_tools(self):
        """Expose only valid arguments for this turn, leaving the ledger checks in place."""
        parent = self.initial["candidate_id"]
        pending = [r["candidate_id"] for r in self.records if r["status"] == "pending"]
        initial = not self.tool_counts["get_task_state"]
        budget = self.task.budget
        batch = budget.candidates_per_step
        future = max(
            0,
            min(
                len(self.choices()),
                (budget.max_steps - self.steps) * batch,
                budget.max_proposals - self.proposals,
                budget.max_docking_evaluations - self.calls - len(pending),
            ),
        )
        checked = self.checks.get(self.best["candidate_id"], {}) if not (future or pending) else {}
        contact = checked.get("inspect_contact_evidence", 0)
        final = (
            1
            + int(not contact)
            + int(not contact or checked.get("check_candidate_assay", 0) <= contact)
        )
        needed = (
            int(initial)
            + int(parent not in self.inspected)
            + len(pending)
            + future
            + (future + batch - 1) // batch
            + final
        )
        used = max(self.tool_calls, self.api_usage.get("attempted_tool_calls", 0))
        if used + needed > self.task.codex.max_tool_calls:
            raise ModelError("tool_call_budget")
        if initial:
            return {"get_task_state": arguments()}
        if parent not in self.inspected:
            return candidate_tool("inspect_ligand", parent)
        if pending:
            return candidate_tool("evaluate_candidate", *pending)
        if self.edits_remaining():
            options, count = self.batch()
            fragments = {}
            for row in options:
                edit = row["edit"]
                key = (edit["operation"], edit["atom_index"])
                fragments.setdefault(key, []).append(edit["fragment_smiles"])
            edits = edit_options(fragments, count)
            controls = [r["name"] for r in options if r["name"] in CONTROLS]
            hint = "Choose distinct edits. Use atom_index = map number minus one."
            if controls:
                hint += f" Include {min(len(controls), count)} of: {', '.join(controls)}."
            if required := self.required_extensions(options, count):
                names = ", ".join(r["name"] for r in required)
                hint += f" Include at least one of {names} (atom_index=23)."
            edits["description"] = hint
            return {"edit_ligand": arguments(parent_id=ids(parent), edits=edits)}

        cid = self.best["candidate_id"]
        checks = self.checks.get(cid, {})
        if "inspect_contact_evidence" not in checks:
            return candidate_tool("inspect_contact_evidence", cid)
        if checks.get("check_candidate_assay", 0) <= checks["inspect_contact_evidence"]:
            return candidate_tool("check_candidate_assay", cid)
        return candidate_tool("submit_candidate", cid)

    def validate_panel_edits(self, parent_id, edits):
        """Pure check for the direct domain tool and pre-admission over MCP."""
        if self.candidate(parent_id) is not self.initial:
            raise ValueError("Only the unmodified LWK parent c0000 is eligible")
        if any(r["status"] == "pending" for r in self.records):
            raise ValueError("Call evaluate_candidate on all pending IDs before editing again")
        options, count = self.batch()
        choices = {menu_key(Edit.model_validate(r["edit"])) for r in options}
        requested = []
        if self.method == "codex" and len(edits) != count:
            raise ValueError("Use the current batch size")
        for value in edits:
            key = menu_key(Edit.model_validate(value))
            if key not in choices:
                raise ValueError("Choose a distinct unused attachment from allowed_edits")
            choices.remove(key)
            requested.append(self.menu[key])
        needed = min(len(requested), sum(r["name"] in CONTROLS for r in options))
        if sum(r["name"] in CONTROLS for r in requested) != needed:
            raise ValueError("Finish eligible controls before extensions")
        extensions = self.required_extensions(options, count)
        if extensions and not any(r in requested for r in extensions):
            raise ValueError("Include a remaining extension at map 24")
        return requested

    def _tool(self, name, arguments):
        if name == "edit_ligand":
            requested = self.validate_panel_edits(arguments["parent_id"], arguments["edits"])
        if (
            name == "evaluate_candidate"
            and self.candidate(arguments["candidate_id"])["status"] != "pending"
        ):
            raise ValueError("Only pending panel candidates can be evaluated")
        if name == "submit_candidate":
            if self.edits_remaining():
                raise ValueError("Use the remaining edit batches and evaluate each pending ID")
            if any(r["status"] == "pending" for r in self.records) or not any(
                r["status"] == "ok" and not r["is_initial"] for r in self.records
            ):
                raise ValueError("Incomplete candidate evaluations")
            cid = self.candidate(arguments["candidate_id"])["candidate_id"]
            if "inspect_contact_evidence" not in self.checks.get(cid, {}):
                raise ValueError("Inspect contact evidence for the selected candidate first")
            if (
                self.checks[cid].get("check_candidate_assay", 0)
                <= self.checks[cid]["inspect_contact_evidence"]
            ):
                raise ValueError("Check the selected candidate with check_candidate_assay first")
        result = super()._tool(name, arguments)
        if name == "edit_ligand":
            for record, row in zip(result["candidates"], requested, strict=True):
                record.update(name=row["name"], site=row["site"])
        if name == "inspect_ligand" and result["candidate_id"] == self.initial["candidate_id"]:
            result["allowed_edits"] = [
                dict(
                    name=r["name"],
                    site_1based=r["site"],
                    atom_index=r["edit"]["atom_index"],
                    fragment_smiles=r["edit"]["fragment_smiles"],
                    operation="attach",
                    poses_passed=r["hits"],
                    median_added_to_YY1_A=r["median_distance_A"],
                    control=r["name"] in CONTROLS,
                )
                for r in self.choices()
            ]
        return result


def panel_order(options):
    """Cover slide controls, two more edits at map 24 and two distinct new sites."""
    order = {name: idx for idx, name in enumerate(CONTROLS)}
    by_distance = sorted(options, key=lambda r: (r["median_distance_A"], -r["hits"], r["name"]))
    selected = sorted((r for r in options if r["name"] in order), key=lambda r: order[r["name"]])
    selected.extend([r for r in by_distance if r["site"] == 24 and r not in selected][:2])
    for row in by_distance:
        if row["site"] not in {r["site"] for r in selected}:
            selected.append(row)
    return selected + [r for r in by_distance if r not in selected]


def local_panel(session):
    """A reproducible policy for use without any model account."""
    session.tool("get_task_state", {})
    session.tool("inspect_ligand", {"candidate_id": "initial"})
    choices = panel_order(session.choices())[: session.task.budget.max_proposals]
    for start in range(0, min(len(choices), session.task.budget.max_proposals), 2):
        pair = choices[start : start + 2]
        res = session.tool(
            "edit_ligand", {"parent_id": "c0000", "edits": [r["edit"] for r in pair]}
        )
        for r in res["candidates"]:
            if r["status"] == "pending":
                session.tool("evaluate_candidate", {"candidate_id": r["candidate_id"]})
    chosen = {"candidate_id": session.best["candidate_id"]}
    session.tool("inspect_contact_evidence", chosen)
    session.tool("check_candidate_assay", chosen)
    session.tool("submit_candidate", chosen)


def run_panel(data: Path, output: Path, menu: list, model: str | None = None):
    task = load_task(data / "prepared/task.yaml")
    session = GlueSession(task, output, "codex" if model else "guided", menu)
    try:
        session.initialize()
        if model:
            run_codex(
                session, model, task_instructions=INSTRUCTIONS, tool_schemas=session.panel_tools
            )
        else:
            local_panel(session)
        if session.submitted is None:
            raise RuntimeError("No explicit submission from the molecular harness")
    except Exception as exc:
        session.finish("failed", "execution_error", exc)
        raise
    return session.finish("completed", "submitted")
