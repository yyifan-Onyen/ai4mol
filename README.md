# AI4Mol

AI4Mol is a research harness for molecular design. An agent decides which evidence to collect, which candidate to test and when to stop. Each decision is recorded alongside the tool call and its result.

[![The AI4Mol decision loop and full tool catalogs for molecular research and read-only review](docs/figures/ai4mol-teaser.png)](docs/figures/ai4mol-teaser.pdf)

[Vector PDF](docs/figures/ai4mol-teaser.pdf) · [Editable SVG](docs/figures/ai4mol-teaser.svg) · [High-resolution PNG](docs/figures/ai4mol-teaser.png)

## How the agent decides

1. **Identify the evidence gap.** The agent receives a goal, the prepared task, prior observations and the remaining budget. It can look up records, inspect a candidate or request a measurement.
2. **Choose one action.** The harness offers tools and arguments valid for the current state. It checks the choice, runs the tool and returns the result or failure. The next decision uses that observation.
3. **Continue or stop.** In autonomous research mode, the agent can request another round with `continue_search` when another test could change the answer. It can also call `submit_candidate` to recommend one or two candidates, or choose `none` and explain why. Each round has a separate reflection step.

The default ceiling is **5 rounds**, **10 calls per round** and **2 fresh prediction batches per round** where applicable. The last call is reserved for a decision. A batch can contain several predicted structures. Reusing a cached result adds no independent replicate.

The [research tool registry](src/ligand_opt/experiment_tools.py) and its extensions expose **25 tools** across configurations. A separate [read-only review agent](src/ligand_opt/review_agent.py) has **15 tools** for auditing evidence. The two modes share `read_pdb_entry` and `read_uniprot_record`, giving **38 distinct tool names**. Availability depends on the task, prepared data, enabled backends and run state.

## Try the workflow offline

Use Python 3.11 in a checkout of this repository. The following tests use local fixtures and scripted decisions. They require no model weights, API credentials or new structure predictions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,codex,glue-report]'
ligopt agent --help
python -m pytest -q tests/test_autonomous_research.py
```

For the broader Python suite, run `python -m pytest -q`. Live docking tests require explicit opt-in. The Studio tests run with `(cd ligopt-studio && node --test tests/*.test.js)` on Node.js 20.12 or newer.

## Run a study

A live run needs a task with prepared molecular inputs and a decision model. The [task schema](src/ligand_opt/models.py) describes the receptor, initial ligand, search space and constraints. Use `ligopt make-task --help` for input preparation. Set `LIGOPT_DATA_ROOT` to override the default data directory, `~/.local/share/ai4mol`.

- **Local inference** uses a cached copy of `Qwen/Qwen3-4B-Instruct-2507`. Set `LIGOPT_LOCAL_PYTHON` to a Python interpreter with PyTorch and Transformers installed.
- **Hosted inference** is optional. Supply `--model gpt-5.5` or `--model gpt-5.4-nano` and set `OPENAI_API_KEY` locally. This sends study context and observations to the API and can incur charges.

Replace the task path with your own YAML file and choose a new output directory.

```bash
ligopt agent path/to/task.yaml \
  --goal "Which candidate has the strongest support under the stated constraints?" \
  --rounds 5 --calls 10 --fresh-budget 2 \
  --output runs/study-01
```

For a single-receptor task, supplying `--goal` turns on autonomous research. Without it, the first qualifying design evaluation triggers round review. The prepared protein-pair task uses autonomous research by default. Boltz-2 and OpenFold3 require separate runtimes, model assets and prepared inputs. This repository excludes model weights, external datasets and private run archives.

## Inspect the evidence

Start the local workspace with `ligopt studio` and open [localhost:8765](http://127.0.0.1:8765/). A completed autonomous research run also produces files that can be reviewed independently.

| File | What it records |
| --- | --- |
| `protocol.json` | Task identity, model, run mode and limits |
| `research_trace.jsonl` | Decisions, tool names, arguments and observations in order |
| `round_*/reflection.json` | Findings and suggested follow-up tests for each round |
| `research_report.md` and `research_report.json` | Evidence, predictions, experimental records and unresolved questions |
| `results.json` | Selected candidates and the stopping reason |

The [memory bank](src/ligand_opt/memory_bank.py) stores episodes for a matching task. In research mode, the agent retrieves earlier runs on demand. Reflection updates the evidence available to later decisions without changing model weights. Computational predictions alone cannot establish experimental binding or stability.

[Decision loop](src/ligand_opt/experiment_agent.py) · [Tool policy](src/ligand_opt/agent_policy.py) · [Structure tools](src/ligand_opt/ternary_tools.py) · [Reflection](src/ligand_opt/reflection.py) · [Studio](ligopt-studio/)
