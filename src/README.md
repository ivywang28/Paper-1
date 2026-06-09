# Source Layout Note

The current Workflow 6.4 code lives in `workflows/`, `modules/`, `metrics/`,
and `scripts/`.

This directory is kept so the baseline freeze command
`git add configs scripts src ...` remains valid. Do not move the active
Workflow 6.4 implementation here before the full benchmark is complete.
