# pangenome-growth-curves
Python script for calculating and plotting pangenome growth curves. Fits heaps power law to models for pangenome growth.

Example Usage:
```
  python fit_pangenome_growth.py growth.tsv
  python fit_pangenome_growth.py growth.tsv --pdf growth_fits.pdf --log
  python fit_pangenome_growth.py growth.tsv -c all --summary-tsv fits.tsv
  python fit_pangenome_growth.py growth.tsv -c 1,3 -s 4

```

Example growth.tsv files are provided in units of base pairs (bp) and nodes for multiple existing pangenomes. These files can be produced from pangenomes using panacus (https://github.com/codialab/panacus).


