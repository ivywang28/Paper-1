# Workflow 6.4 Environment

Environment observed during the baseline freeze.

- OS: Windows-10-10.0.26200-SP0
- Architecture: AMD64
- Python: 3.11.0
- Python executable: `C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe`
- GPU: NVIDIA GeForce RTX 3060
- GPU memory: 12288 MiB
- NVIDIA driver: 581.95

## Python Packages

- numpy==1.26.4
- scipy==1.16.3
- Pillow==11.2.1
- pytest==9.0.3

## Runtime Notes

The 3-category repaired validation with 15 queries, 18 support settings, and
two resolutions took about 52 minutes in this environment.

The 10-category full benchmark will be substantially longer. Use category-level
resume through `scripts/run_workflow6_4_full_mvtec3d.sh`.
