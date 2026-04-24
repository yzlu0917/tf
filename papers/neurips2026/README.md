# NeurIPS 2026 Draft (LaTeX)

## Build

```bash
cd papers/neurips2026
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Output: `papers/neurips2026/main.pdf`

## NeurIPS Entry File

- `main_neurips.tex` is provided as a submission-oriented entry.
- If `neurips_2025.sty` exists in your TeX path, it defaults to anonymous review mode.
- Otherwise it falls back to local `article` mode so you can still compile and edit.
- For arXiv/preprint mode, switch the package line to `\usepackage[preprint]{neurips_2025}`.
- For camera-ready mode, switch it to `\usepackage[final]{neurips_2025}`.

Build:

```bash
cd papers/neurips2026
pdflatex main_neurips.tex
bibtex main_neurips
pdflatex main_neurips.tex
pdflatex main_neurips.tex
```

Output: `papers/neurips2026/main_neurips.pdf`

## Supplement

```bash
cd papers/neurips2026
pdflatex supplement.tex
pdflatex supplement.tex
```

Output: `papers/neurips2026/supplement.pdf`

## Single PDF (Main + Supplement)

```bash
cd papers/neurips2026
# Option A (if pdfunite is available):
pdfunite main_neurips.pdf supplement.pdf paper_all_in_one.pdf

# Option B (portable fallback via Ghostscript):
gs -dBATCH -dNOPAUSE -q -sDEVICE=pdfwrite \
  -sOutputFile=paper_all_in_one.pdf \
  main_neurips.pdf supplement.pdf
```

Output: `papers/neurips2026/paper_all_in_one.pdf`

## Submission Notes

- `main_neurips.tex` is the anonymous-review entry file.
- `supplement.tex` contains appendices and a submission-oriented paper checklist section.
- `paper_all_in_one.pdf` is the artifact closest to a NeurIPS-style single-PDF submission bundle.

## Notes

- Current draft is a complete, compilable submission-oriented manuscript.
- It uses locked source-table numbers from `artifacts/` for reproducibility.
- When the official NeurIPS style file is available, `main_neurips.tex` is already set up to compile in anonymous review mode.
