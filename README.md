# What Happens When the Hints Disappear? Dissociating Saved Context Portability from Interface Dependence in Frozen-Weight Language Models

> When an AI agent practices inside a hint-rich workspace, does its saved memory note stay portable once on-screen hints disappear?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Persistent LLM agents inside code editors, browsers, and workflow harnesses adapt across sessions through saved notes and context files rather than weight updates. Modern workspaces surround these agents with continuous live guidance such as inline fixes, visual selectors, and step-level hints. In human learning, constant guidance often hurts unassisted transfer once hints are turned off. It has been unclear whether frozen-weight language models suffer the same guidance dependence or instead use live hints to distill cleaner saved notes.

## Methodology and Result

We ran a pre-registered Forked-Memory 2x2 Dissociation benchmark (`SEED = 202604`) across 30 randomized navigation graphs scored with a deterministic Python graph oracle and zero LLM judges (9,534 main-sweep calls across DeepSeek V4.1 Flash 1017, GPT 6 Luna, local Qwen3-4B, and local Llama-3.1-8B; 0 reasoning tokens). Each agent completed four practice episodes with either truthful on-screen hints (Hint-Trained) or length-matched neutral plaques (Neutral-Trained), with exactly four end-of-episode turns to consolidate a six-entry JSON memory note. Each note was then frozen byte-for-byte (240/240 SHA-256 verified) and tested across two identical graduation forks: Hints On and Bare Workspace.

Instead of uniform interface dependence, outcomes split cleanly by model scale. Both compact local models gained large portability advantages from hint-guided practice when tested bare: Qwen3-4B improved by +46.7 pp (95% CI [+30.0, +62.5], `p_Holm = 0.0005`) and Llama-3.1-8B improved by +30.8 pp ([+15.8, +45.8], `p_Holm = 0.0026`). Deterministic note audits traced these gains to higher Oracle Note Coverage (86.7% vs. 42.8% on Qwen3-4B, Spearman `rho = +0.934`; 86.7% vs. 55.6% on Llama-3.1-8B, `rho = +0.680`). Without hints during practice, Qwen3-4B dropped consolidation slots (3.0 vs. 5.2 entries) and Llama-3.1-8B wrote self-poisoned negative rules that overrode truthful live hints on 52/69 (75.4%) failed steps. At frontier scale, DeepSeek V4.1 Flash reached 100.0% in all four cells (0.0 pp, TOST +/-5 pp equivalent, `p < 0.0001`), while GPT 6 Luna was the only model trending negative (-6.7 pp, `p_Holm = 0.2883`) after writing empty `[]` notes on 2/30 hint-trained maps.

## Conclusion

Structured consolidation turns truthful live hints into a memory-distillation scaffold for compact 4B to 8B agents rather than a crutch, while sporadic empty-note skipping appears only at frontier scale. Production harnesses should enforce non-empty structured note schemas and verify note fidelity before freezing context. These results characterize frozen-weight AI agents only and do not imply equivalent human learning behavior; a paired IRB-approved follow-up study should compare software developers learning an unfamiliar API with inline hints versus neutral syntax highlighting on a bare-editor transfer test.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`, `results/local_*.jsonl`: Raw practice, consolidation, and forked graduation logs across all four models.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
