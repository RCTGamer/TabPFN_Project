# Course report: Mixture of Contexts vs CRUMB

`main.tex` (ACL style, `preprint` option so the author block shows), `custom.bib`, the ACL style files
(`acl.sty`, `acl_natbib.bst`, from github.com/acl-org/acl-style-files) and `figures/`. `main.pdf` is the compiled
report.

Build locally with `latexmk -pdf main.tex`, or upload the folder to Overleaf (pdfLaTeX).

## Still to fill in (printed in red in the PDF)

1. Name, student ID, course and email in the `\author` block.
2. Table "CRUMB's TabArena results ... next to this reproduction": our 5-method ranks (only CRUMB's five methods
   ranked against each other, as in the paper). On the server, from the repo root with `.venv` active:

   ```bash
   python - <<'PY'
   from tabpfn_lab.experiments import read_results
   from tabpfn_lab.ranking import rank_table
   five = ["full", "knn", "crumb_paper", "micp", "random"]
   for label, path in (("E8", "results/tables/crumb_bench_tabarena.csv"), ("E1", "results/tables/crumb_bench_tabarena_e1.csv")):
       t, info = rank_table(read_results(path), "crumb_paper", five)
       print(label, info)
       print(t[["method", "avg_rank", "ci95", "acc_pct", "p_group_holm", "p_dataset_holm"]].round(4).to_string(index=False))
   PY
   ```

   Put the E8 `avg_rank` values in the "Rank E=8" column (and, if you like, add an E=1 rank column).
3. Bibliography: `custom.bib` marks what was taken from the uploaded PDFs and what was written from memory; check the
   latter, and the `tabpfn35` entry.
4. Your course's rules on disclosing AI assistance: a commented-out Acknowledgments section is in `main.tex`.

## Figure

`figures/rank_vs_time.pdf` is drawn from `figures/rank_vs_time_data.csv` (the combined E8 / E1 / K ranks table,
without run 4's 8-member expert rows and the 8-cluster fitted-temperature row):

```bash
python scripts/plot_rank_time.py paper/figures/rank_vs_time_data.csv --paper --filled K \
    --run-names E8="8 estimators" E1="1 estimator" K="8 estimators, each context fitted once" \
    --place experts_k8_default=0,-13,center micp=9,0,left --out paper/figures/rank_vs_time.pdf
```
