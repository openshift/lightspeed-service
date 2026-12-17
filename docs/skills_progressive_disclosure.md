# Skills and progressive disclosure

OLS uses native skills through the pinned Base v0.1.3 dependency, which supports `skills_dir` independently of host tools.

## Author a skill

Put an immediate child directory under `skills/` and use the exact filename `SKILL.md`:

```text
skills/
  example-troubleshooting/
    SKILL.md
    references/
      diagnostics.md
```

Start `SKILL.md` with YAML frontmatter:

```yaml
---
name: example-troubleshooting
description: Diagnose an example failure using the available OpenShift tools.
---
```

Put triage steps in the Markdown body and link to supporting files by relative path. Base makes the descriptions available to the model, which can then read the instructions and any references it needs. OLS does not inject all skill content into each prompt or assign relevance scores. The streaming API can report `skill_load_started` when an instruction file is read.

## Deployment

OLS includes the existing `skills/` directory in its image and packages the same files in its wheel. Startup-created executors receive the skills root independently of the request's working directory. Keep skills read-only; scratch is optional, writable, and request-scoped. OLS does not enable a shell to run scripts bundled with a skill. Write service skills to work with admitted tools and readable references.
