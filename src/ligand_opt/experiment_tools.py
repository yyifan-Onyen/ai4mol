"""A single, capability-based molecular tool registry. Plugins add measurements, not stages."""

from copy import deepcopy
from itertools import permutations
from math import isfinite
from pathlib import Path

from . import bindingdb
from .chemistry import canonical
from .evidence import ASSAY_TOOL
from .harness_feedback import remaining
from .harness_stages import candidate_menu
from .mcp_tools import TOOL_NAMES, enabled_tools
from .memory_bank import measurement_key
from .models import Edit
from .target_references import REFERENCE_TOOLS
from .utils import write_json

COMMON = {
    "get_task_state": "Read the molecular objective, candidate identities and remaining budget.",
    "inspect_ligand": "Read a candidate structure and its zero-based atom table.",
    "edit_ligand": "Make a feasible molecular edit from the reference by label. Returns a new local ID; no prediction.",
    "evaluate_candidate": "Dock the given molecule (including reference) with Vina, a single-receptor diagnostic.",
    "get_history": "Read proposal and evaluation history for this episode.",
    "review_failures": "Inspect failed tests, tool errors and diagnostic evidence.",
    "inspect_contact_evidence": "Inspect contacts of evaluated structures by method and condition. Docking reports receptor contacts only.",
    "inspect_pose_agreement": "Compare saved docked conformers of the same structure.",
    "check_candidate_assay": "Compare docked molecule and reference using the task's computational threshold only.",
    "memory_examples": "Read an earlier experiment, actions, outcomes and failures by episode ID.",
    "submit_candidate": "Stop the entire run. Choose an eligible ID, an ordered pair separated by a comma, or none to abstain. Explain why to stop.",
    "continue_search": "After review, start another round. State what further test could change the decision and why.",
    ASSAY_TOOL: "Search frozen training assay rows for this compound. Distinguish exact matches from neighbors.",
    **{
        name: bindingdb.DESCRIPTION
        if name == bindingdb.TOOL
        else "Read the prepared " + source + " record for the target."
        for name, source in REFERENCE_TOOLS.items()
    },
}


def objective_measurement(row, tests, known):
    """A new measurement can be negative. A control or cache replay is not a new test."""
    if (
        row.get("method") not in tests
        or row.get("control", True)
        or row.get("status", "ok") != "ok"
    ):
        return False
    if row.get("cached") and measurement_key(row) in known:
        return False
    if row["method"] == "evaluate_candidate":
        score = row.get("binary_vina")
        return isinstance(score, (int, float)) and isfinite(score)
    return row.get("total", 0) > 0 and 0 <= row.get("hits", -1) <= row["total"]


def chemical_menu(task):
    initial = canonical(task.initial_ligand.smiles)
    actions, _ = candidate_menu(
        dict(candidate_id="c0000", smiles=initial), initial, task.constraints, [], {initial}
    )
    return {
        f"{op}@{idx}:{frag or '-'}": Edit(
            operation=op, atom_index=idx, fragment_smiles=frag, rationale="feasible"
        )
        for (op, idx), fragments in actions.items()
        for frag in fragments
    }


def notebook_entry(round_name, index, name, args, result):
    """Compact working notes; full observations are in the immutable per-call ledger."""
    entry = dict(
        ref=f"{round_name}/{index}", tool=name, choice=args["choice"], decision=args["note"]
    )
    if result.get("status") == "unavailable":
        entry["failure"] = result.get("reason")
    elif name in REFERENCE_TOOLS:
        entry["source"] = result.get("url")
        data = result.get("data", {})
        if name == bindingdb.TOOL:
            entry["source"] = data.get("url")
            entry["summary"] = {
                k: data[k]
                for k in ("accession", "scope", "total_rows", "endpoint_counts", "truncated")
                if k in data
            }
            entry["historical_measurements"] = [
                {k: row[k] for k in ("monomer_id", "endpoint", "relation", "value_nm")}
                for row in data.get("records", [])
            ]
        elif data.get("function"):
            entry["summary"] = data["function"][0][:440]
        elif data.get("partners"):
            entry["partners"] = [row["name"] for row in data["partners"]]
        else:
            entry["summary"] = {
                k: data[k] for k in ("title", "Chains", "entryId", "globalMetricValue") if k in data
            }
    elif "method" not in result:
        entry["observed"] = {
            k: result[k] for k in ("candidate_id", "status", "design", "decision") if k in result
        }
    return entry


class ExperimentTools:
    def __init__(
        self,
        session,
        menu,
        memory,
        plugins=(),
        *,
        baseline="reference",
        research=False,
        sources=None,
    ):
        self.session = session
        self.research = research
        self.sources = sources
        self.assay_reader = None
        self.notebook = []
        self.current_episodes = []
        self.memory = memory
        self.menu = menu
        self.candidates = {
            "c0000": dict(
                candidate_id="c0000", name=baseline, smiles=session.initial_smiles, site=None
            )
        }
        self.used = set()
        self.observations = []
        self.prior = []
        self.comparisons = []
        self.known = {measurement_key(r) for r in memory.get("measurements", [])}
        self.boundary = None
        self.last_call = False
        self.can_continue = False
        self.continuing = False
        self.measurement_history = []
        self.choices = []
        self.selection = None
        self.failures = []
        self.plugins = plugins
        self.providers = {}
        self.evaluators = {"evaluate_candidate"}
        self.goal_tests = set()
        self.control_ids = {"c0000"}
        active = enabled_tools(
            session.task.codex.failure_credit, session.references, bool(session.evidence.assays)
        )
        self.descriptions = {k: COMMON[k] for k in [*active, "memory_examples", "continue_search"]}
        self.unavailable = {
            k: "Missing prepared source or disabled by task" for k in TOOL_NAMES if k not in active
        }
        if self.research:
            self.descriptions["continue_search"] = (
                "Close this round for reflection and start another if further research could change the answer."
            )
            self.descriptions["memory_examples"] = (
                "Retrieve a past episode by ID, on demand. Historical IDs are not candidates in this run."
            )
        if self.sources and session.evidence.mode != "off":
            from .pair_references import LOOKUPS

            for name, description in LOOKUPS.items():
                self.descriptions[name] = description
                self.unavailable.pop(name, None)
            self.descriptions["edit_ligand"] = (
                "Attach a group by label at a one-based scaffold atom (atom table index + 1). All choices are unranked. Returns an untested ID."
            )
        for plugin in plugins:
            if set(plugin.descriptions) & set(self.descriptions):
                raise ValueError("Duplicate tool registration")
            plugin.bind(self)
            self.evaluators.update(plugin.evaluators)
            self.goal_tests.update(plugin.evaluators)
            self.control_ids.update(getattr(plugin, "control_ids", ()))
            self.providers.update({k: plugin for k in plugin.descriptions})
            self.descriptions.update(plugin.descriptions)
        if not self.goal_tests:
            self.goal_tests.add("evaluate_candidate")

    def resume(self, previous):
        """Carry the live molecules forward without charging or replaying previous tests."""
        s, old = self.session, previous.session
        s.records, s.seen = old.records, old.seen
        s.initial, s.best = old.initial, old.best
        self.candidates.update(deepcopy(previous.candidates))
        self.prior = previous.evidence()
        self.notebook = list(previous.notebook)
        self.current_episodes = list(previous.current_episodes)
        for plugin, prior in zip(self.plugins, previous.plugins, strict=True):
            if hasattr(plugin, "resume"):
                plugin.resume(prior)

    def evidence(self):
        compared = {r["candidate_id"]: r for r in self.comparisons}
        return [compared.get(r["candidate_id"], r) for r in self.prior] + self.observations

    def coverage(self):
        """Expose gaps without prescribing a method, ordering tests or ranking molecules."""
        evidence = self.evidence()
        tested = {r["candidate_id"] for r in evidence if r["method"] in self.goal_tests}
        return dict(
            tests_of_objective=sorted(self.goal_tests),
            measured=[
                [r["candidate_id"], r["design"], r["method"], r["condition"]]
                for r in evidence
                if r["method"] in self.goal_tests
            ],
            untested_designs={
                k: v["name"] for k, v in self.candidates.items() if k != "c0000" and k not in tested
            },
            fresh_budget_left=sum(getattr(p, "fresh", 0) for p in self.plugins),
        )

    def citations(self):
        return [
            i
            for i, v in self.session.evidence.reads.items()
            if v.get("candidate_id", "c0000") == "c0000"
        ]

    def available(self, *, charged=False):
        s = self.session
        ids = list(self.candidates)
        docked = [key for key in ids if s.candidate(key)["status"] == "ok"]
        eligible = [
            key
            for key in ids
            if key != "c0000"
            and (
                all(p.eligible(self.candidates[key]) for p in self.plugins)
                if self.plugins
                else key in docked
            )
        ]
        edits = [k for k in self.menu if k not in {x["name"] for x in self.candidates.values()}]
        if s.evidence.mode == "required":
            try:
                s.evidence.citations("c0000", self.citations(), "source")
            except ValueError:
                edits = []
        contact = [
            k for k in docked if "distance_contacts" in (s.candidate(k).get("contacts") or {})
        ]
        contact_ids = set(contact) if "c0000" in contact else set()
        for provider in self.plugins:
            contact_ids.update(getattr(provider, "contact_records", {}))
        actions = dict(
            get_task_state=["current"],
            inspect_ligand=ids,
            edit_ligand=edits if not s.budget_reason() and s.steps < self.max_edits else [],
            evaluate_candidate=[
                k for k in ids if s.candidate(k)["status"] in ("reference", "pending")
            ]
            if s.calls < s.task.budget.max_docking_evaluations
            else [],
            get_history=["recent"],
            review_failures=["current"],
            check_candidate_assay=docked if "c0000" in docked else [],
            inspect_contact_evidence=sorted(contact_ids),
            inspect_pose_agreement=[
                k
                for k in docked
                if s.candidate(k).get("pose_sdf")
                and Path(s.candidate(k)["pose_sdf"]).with_name("poses.sdf").is_file()
            ],
            memory_examples=[r["id"][:12] for r in self.memory["recent"]],
        )
        actions.update({k: ["target"] for k in s.evidence.tools})
        if self.sources and s.evidence.mode != "off":
            from .pair_references import LOOKUPS

            actions.update({name: list(self.sources.catalog) for name in LOOKUPS})
        if self.assay_reader:
            actions["read_experimental_history"] = ["verified_records"]
        if self.research and self.can_continue and self.choices:
            actions["continue_search"] = ["next_round"]
        actions[ASSAY_TOOL] = ids
        for plugin in self.plugins:
            options = plugin.available()
            if not options.keys() <= plugin.descriptions.keys():
                raise ValueError("Unexpected plugin capability")
            actions.update(options)
        actions["submit_candidate"] = [
            *eligible,
            *[a + "," + b for a, b in permutations(eligible, 2)],
            "none",
        ]
        if (
            self.boundary
            or self.last_call
            or s.tool_calls + int(not charged) >= s.task.codex.max_tool_calls
        ):
            final = {"submit_candidate": actions["submit_candidate"]}
            if self.can_continue:
                final["continue_search"] = ["next_round"]
            return final
        return {
            name: items
            for name, choices in actions.items()
            if name in self.descriptions
            and (items := [c for c in choices if (name, c) not in self.used])
        }

    def schemas(self):
        self.last_offered = self.available()
        return {
            name: dict(
                type="object",
                properties={
                    "choice": dict(type="string", enum=options),
                    "note": dict(
                        type="string",
                        description="Brief hypothesis, failed observation or decision evidence.",
                    ),
                },
                required=["choice", "note"],
                additionalProperties=False,
            )
            for name, options in self.last_offered.items()
        }

    def register(self, session, server):
        self.session = session
        self.max_edits = min(session.task.budget.max_proposals, session.task.budget.max_steps)

        def add(name, description):
            def invoke(choice: str, note: str) -> dict:
                return session.tool(name, dict(choice=choice, note=note))

            server.add_tool(invoke, name=name, description=description)

        for name, description in self.descriptions.items():
            add(name, description)

    def call(self, s, name, args):
        before = len(self.observations)
        result = self._run(s, name, args)
        if self.research:
            self.notebook.append(notebook_entry(s.output.name, s.tool_calls, name, args, result))
        if not self.research and name in self.goal_tests and len(self.observations) > before:
            row = self.observations[-1]
            if objective_measurement(row, self.goal_tests, self.known):
                self.boundary = dict(
                    design=row["design"],
                    method=row["method"],
                    condition=row["condition"],
                    candidate_id=row["candidate_id"],
                    cached=row.get("cached"),
                )
        if name in self.evaluators or name == "edit_ligand":
            return dict(**result, coverage=self.coverage())
        return result

    def _run(self, s, name, args):
        choice, note = args["choice"], args["note"]
        if (
            choice not in self.available(charged=True).get(name, [])
            or not note.strip()
            or len(note) > 800
        ):
            raise ValueError("Unavailable action or missing evidence note")
        self.used.add((name, choice))
        self.choices.append(dict(tool=name, choice=choice, note=note))
        if name in {"edit_ligand", "evaluate_candidate"} or name in self.providers:
            self.used.difference_update(
                {
                    ("get_task_state", "current"),
                    ("get_history", "recent"),
                    ("review_failures", "current"),
                }
            )
        if self.sources and name in REFERENCE_TOOLS and choice in self.sources.catalog:
            result = self.sources.lookup(name, choice)
            if result["status"] != "ok":
                self.failures.append(dict(tool=name, choice=choice, reason=result["reason"]))
            return result
        if name == "read_experimental_history":
            self.measurement_history = self.assay_reader()
            return dict(records=self.measurement_history, kind="reported_measurements")
        if name == "memory_examples":
            item = next(r for r in self.memory["recent"] if r["id"].startswith(choice))
            return {
                k: item.get(k)
                for k in (
                    "status",
                    "observations",
                    "failures",
                    "selected",
                    "actions",
                    "examples",
                    "reflection",
                    "research_notes",
                )
                if k != "research_notes" or k in item
            }
        if name == "continue_search":
            self.continuing = True
            s.closed = True
            s.decision("continue_search", evidence=note)
            return dict(decision="continue", reason=note)
        if name == "submit_candidate":
            self.selection = [] if choice == "none" else choice.split(",")
            s.submitted = s.candidate(self.selection[0]) if self.selection else None
            s.closed = True
            s.decision(
                "final_selection",
                candidate_id=self.selection[0] if self.selection else None,
                selected=self.selection,
                source="agent",
                evidence=note,
            )
            return dict(
                submitted=dict(candidate_id=self.selection[0] if self.selection else None),
                priority=self.selection,
            )
        if name == "edit_ligand":
            edit = self.menu[choice].model_copy(update={"rationale": note})
            s.steps += 1
            citations = s.evidence.citations("c0000", self.citations(), note)
            rec = s.propose("c0000", edit, citations=citations, evidence_note=note)
            if rec["status"] != "pending":
                self.failures.append(dict(tool=name, choice=choice, reason=rec["status"]))
                return dict(status=rec["status"])
            cid = rec["candidate_id"]
            self.candidates[cid] = dict(
                candidate_id=cid, name=choice, smiles=rec["smiles"], site=edit.atom_index + 1
            )
            return dict(
                candidate_id=cid,
                design=choice,
                feasible=True,
                status="proposed_only",
                measured=False,
            )
        if name == "evaluate_candidate":
            r = s.candidate(choice)
            if r is s.initial:
                r["status"] = "pending"
            result = s.evaluate(choice)
            if result["status"] != "ok":
                self.failures.append(dict(tool=name, choice=choice, reason=result["status"]))
                return dict(status=result["status"], candidate_id=choice)
            design = self.candidates[choice]
            design["binary_vina"] = result["score"]
            row = dict(
                design=design["name"],
                candidate_id=choice,
                control=r is s.initial,
                method=name,
                condition=str(s.seed),
                binary_vina=result["score"],
            )
            self.observations.append(row)
            if not self.plugins and s.initial.get("status") == "ok":
                # A late reference completes prior comparisons without rewriting past episodes.
                if row["control"]:
                    self.comparisons = [dict(o) for o in self.prior if not o["control"]]
                for obs in self.comparisons if row["control"] else [row]:
                    delta = s.initial["score"] - obs["binary_vina"]
                    hit = int(delta >= s.task.min_improvement)
                    obs.update(
                        improvement=round(delta, 5),
                        hits=hit,
                        total=1,
                        comparison="passes" if hit else "below required improvement",
                        problems=[] if hit else ["docking_cutoff_missed"],
                    )
            return dict(**row, status="ok")
        if name in TOOL_NAMES:
            if name == "inspect_contact_evidence":
                records = [
                    row
                    for p in self.plugins
                    for row in getattr(p, "contact_records", {}).get(choice, [])
                ]
                if records:
                    result = dict(candidate_id=choice, structures=records)
                    if all(
                        "distance_contacts" in (s.candidate(cid).get("contacts") or {})
                        for cid in ("c0000", choice)
                    ):
                        result["docking"] = s._molecular_tool(name, dict(candidate_id=choice))
                    return result
            if name == ASSAY_TOOL:
                return s.evidence.search(s.candidate(choice), 5, 0.4)
            if name == "get_task_state":
                if self.research:
                    return dict(
                        remaining=remaining(s),
                        candidates={k: v["name"] for k, v in self.candidates.items()},
                        coverage=self.coverage(),
                    )
                return dict(
                    task=s.task.task_id,
                    target=s.task.target.name,
                    remaining=remaining(s),
                    candidates={k: v["name"] for k, v in self.candidates.items()},
                    evidence=s.evidence.context(),
                )
            if name == "review_failures":
                return dict(
                    failures=self.failures,
                    observations=self.evidence(),
                    diagnostics=s._molecular_tool(name, {}),
                )
            observation = s._molecular_tool(name, dict(candidate_id=choice))
            return observation
        folder = s.output / "evidence" / str(s.tool_calls)
        folder.mkdir(parents=True)
        try:
            result = self.providers[name].measure(s, folder, name, choice)
        except (RuntimeError, TimeoutError, BlockingIOError) as exc:
            # Infrastructure failure is never a negative molecular example.
            problem = dict(tool=name, choice=choice, reason=type(exc).__name__)
            self.failures.append(problem)
            write_json(folder / "failure.json", dict(problem, detail=str(exc)))
            return dict(status="unavailable", **problem)
        if "method" in result:
            self.observations.append(result)
            self.used.discard(("inspect_contact_evidence", result["candidate_id"]))
        write_json(folder / "observation.json", result)
        return result
