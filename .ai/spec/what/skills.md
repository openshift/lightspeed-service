# Skills

Native skills provide reusable instructions and reference files to the Base agent. The service pins Base v0.1.3, which supports `skills_dir` independently of host tools.

- A skill is an immediate child directory of the skills root with a case-sensitive `SKILL.md`. Give it YAML frontmatter with `name` and `description`. Add supporting files alongside it or in subdirectories.
- Base exposes the skill descriptions to the model. The model loads instructions and supporting files on demand from `/skills/<name>/`; OLS does not rank skills through hybrid retrieval or concatenate their files into the prompt.
- OLS packages the existing skills and supplies their directory when constructing its executors. The directory is separate from per-query scratch. OLS exposes the skill files for reads without enabling the host shell or general host filesystem access.
- Base uses `skills_dir=None` to disable discovery. There is no independent enable flag or implicit lookup in the query working directory.
- OLS streams `skill_load_started` for an instruction load. This is not a scored `skill_selected` event or a guarantee that every matching query loads a skill.

See [authoring skills](../../../docs/skills_progressive_disclosure.md) for the layout and deployment details.
