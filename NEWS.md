# milr v0.4.0

* Remove dependency: `glmnet`.
* Use OOP style for model fitting in C++.
* Add ADMM method for `milr`.

# milr v0.3.2

* Remove dependency: `pipeR`, `RcppParallel`.
* Update `Roxygen2` version.
* Update tests.
* Update example `\dontrun` blocks.

# milr v0.3.0

* Remove dependency: `assertthat`, `purrr`
* Performance tuning with rewriting some functions with `RcppParallel`.
* Fix the NULL return in `predict.milr` and `predict.softmax`.
* Add some tests for `milr`.
* Add vignette based on the published R Journal.

# milr v0.2.0

* New options for `numLambda` for `milr`, tolerance.
* Add option for output the labels of bags/instances into `fitted` and `predict` functions.
* Use the coefficients of ridge regression acquired by `glmnet` as initial values for `p > n` problems.

# milr v0.1.0

* First release on CRAN.
