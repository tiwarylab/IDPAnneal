# notebooks

`validation_examples.ipynb` runs every figure over one system, in order,
with a note on what each shows.

Set `GEN_DIR` in the first cell to a module-5 output directory -- the one
holding `training.pkl` and `idpanneal_<seed>.pkl`. Everything else follows
from it.

The pickles are loaded once at the top and the summaries passed to each
figure, so the notebook re-reads nothing.
