# AGENTS.md

Compel converts prompt strings (with weighting/blending syntax like `word+`, `(word)1.1`, `a.blend(b,0.5)`, `("a","b").and()`) into embedding tensors for diffusers pipelines. Python >=3.10, `transformers >=5,<6`. Docs live in `doc/`; the README is the changelog.

## Remote GPU

Do not download large model files here. Instead use the remote GPU at

`ssh -S /tmp/ed_gpu_ssh/ssh.sock -o BatchMode=yes root@121.123.61.16`

scripts/remote_gpu.sh has helpers. Check /root/.cache/huggingface for existing models.

## Commands

- Full test suite (same as CI): `uv run python -m unittest discover -s test -t test`
  - `-t test` is required: test modules import `prompting_test_utils` as a top-level module.
  - Full suite takes ~90s (imports torch/diffusers); run a focused subset while iterating.
- Single test: `PYTHONPATH=test uv run python -m unittest test_compel.CompelTestCase.test_basic_prompt`
- Single file: `uv run python -m unittest discover -s test -t test -p test_smoke.py`
- No linter, formatter, or typecheck is configured (CI lint step is commented out). Verification = the unittest suite.

## Testing quirks

- Tests never download models. They use `DummyTokenizer` / `DummyTransformer` / `DummyT5Tokenizer` from `test/prompting_test_utils.py`; the tokenizer only knows `KNOWN_WORDS` (`a`, `b`, `c`, ...). Extend those dummies rather than using real tokenizers when adding tests.
- `DummyTransformer.forward` asserts batch size == 1; `DummyTokenizer` supports only `do_not_pad` / `max_length` padding.
- `test_diffusers_smoke.py` builds tiny real diffusers components locally.
- Local-SDXL-checkpoint tests are gated on `COMPEL_RUN_LOCAL_CHECKPOINT_TESTS=1` and hardcode machine-specific paths; leave unset.
- One test is skipped by default.
- User-visible changes belong in the README "Changelog" section.

## Architecture

- `src/compel/prompt_parser.py` — parses prompt strings into `Conjunction` / `FlattenedPrompt` / `Blend` objects (syntax documented in `doc/syntax.md`).
- `src/compel/embeddings_provider.py` — tokenization and embedding math: weighting, blending, downweight MASK vs REMOVE, long-text chunking.
- `src/compel/compel.py` — the core `Compel` class.
- `src/compel/convenience_wrappers.py` — `CompelForSD`, `CompelForSDXL`, `CompelForFlux`, returning `LabelledConditioning`.
- `src/compel/__init__.py` re-exports the public API; new public names must be added there.
- Passing multiple tokenizers/text encoders directly to `Compel` is deprecated (prints a warning) and slated for removal in v3.0.
- `SplitLongTextMode` is a `Flag`: exactly one split mode (SENTENCES/PHRASES/WORDS/BRUTAL) and at most one CLS option is required, otherwise `ValueError`.
- `compel-demo*.py/.ipynb` at the repo root are the canonical usage examples.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:46cd31e7 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
