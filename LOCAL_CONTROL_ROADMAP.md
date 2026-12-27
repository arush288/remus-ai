# REMUS local computer-control roadmap

The current repository does not yet contain a general-purpose computer agent. The first one-click release only bootstraps the environment and runs the tiny from-scratch text model.

Planned, permission-based local tools:
- Inspect files inside a user-selected REMUS workspace.
- Create and edit files only inside that workspace.
- Run a small allowlist of development commands after showing the exact command and asking for confirmation.
- Open explicitly named applications.
- Keep an action log and provide a stop/cancel control.

REMUS must not silently run arbitrary shell commands, delete user files, change security settings, or access passwords/tokens. A tiny randomly initialized language model cannot reliably plan or execute natural-language computer tasks; the agent layer needs to be developed and tested separately.
