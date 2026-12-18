# pangenome-growth-curves
Python script for calculating and plotting pangenome growth curves. Fits heaps power law to models for pangenome growth.

Example Usage:
```
  python fit_pangenome_growth.py growth.tsv
  python fit_pangenome_growth.py growth.tsv --pdf growth_fits.pdf --log
  python fit_pangenome_growth.py growth.tsv -c all --summary-tsv fits.tsv
  python fit_pangenome_growth.py growth.tsv -c 1,3 -s 4

```

Example of growth.tsv is provided. This file can easily be produced using panacus (https://github.com/codialab/panacus)


