# research_paper/

Conference-paper package for the Kafka–Spark ICU risk prediction project.

| Path | Content |
|---|---|
| `Research_Paper.docx` | Main editable paper (IEEE-style A4, two columns, editable text and tables, embedded figures) |
| `Research_Paper.pdf` | PDF exported from the .docx with Microsoft Word |
| `figures/` | All diagrams and result graphs (PNG, 400 dpi), including some not used in the paper |
| `references.bib` | BibTeX for the 16 references (all DOIs checked on Crossref) |
| `Research_Notes.md` | Project understanding, code-vs-README discrepancies, verified results, what was not measured |
| `experiments/` | Scripts that produced every number and figure, plus `results/` (raw summaries) |
| `build/` | Document generator (`build_paper.js`, docx-js) and Word-based PDF export (`docx_to_pdf.ps1`) |

## Re-running

1. Start Kafka (KRaft) with `config/kafka_server_kraft.properties` from a copy of the project and create the three topics.
2. `bash experiments/run_all.sh <project_copy> <runs_dir> <dir_with_psutil>` (about 75 min).
3. `python experiments/analyze_streaming.py <runs_dir> experiments/results`
4. From the project copy: `python experiments/ml_evaluation.py --run <runs_dir>/main_n100_t5 --out experiments/results`
5. `python experiments/make_result_figures.py experiments/results figures` and `python experiments/make_diagrams.py figures`
6. `python experiments/make_paper_numbers.py experiments/results <runs_dir> build/results_text.json`
7. `node build/build_paper.js Research_Paper.docx` (needs the `docx` npm package), then
   `powershell -File build/docx_to_pdf.ps1 Research_Paper.docx Research_Paper.pdf`.

Editing the paper directly in Word is fine; re-running step 7 would overwrite manual edits.
