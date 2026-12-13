**`agent_continual_from_assets_declared` on `pybullet_balloons`**

Rendered from the launcher config with round key `balloons-from_assets_declared_opus`, seed 0, by `scripts/dump_continual_arm_prompts.py`. Two scripted rounds: one zero action, then give up. Nothing was sent to a model.

The files follow the order in which the harness assembles the text:

1. [System prompt](1_system_prompt.md)
2. [Sandbox CLAUDE.md](2_sandbox_claude_md.md)
3. [Reference files](3_reference_files.md)
4. [Tools](4_tools.md)
5. [Round 1 query (first round of the run)](5_round_1_query.md)
6. [Round 2 query (continuation after one zero action)](6_round_2_query.md)
