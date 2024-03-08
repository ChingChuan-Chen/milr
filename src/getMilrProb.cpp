#include "common.h"

// [[Rcpp::export]]
arma::vec getMilrProb(const arma::vec& beta, const arma::mat& X, const arma::vec& bag) {
  chk_mat(beta, "beta");
  chk_mat(X, "X");
  chk_mat(bag, "bag");
  
  arma::uvec bag2 = arma::conv_to<arma::uvec>::from(bag - 1);
  arma::uvec uniBag = arma::sort(arma::unique(bag2)), idx;
  arma::vec prob(uniBag.n_elem);
  
  for (arma::uword i = 0; i < uniBag.n_elem; ++i) {
    arma::uvec idx = arma::find(bag2 == uniBag(i));
    prob(i) = 1 - arma::prod(1.0 - logit(X.rows(idx), beta));
  }
  return prob;
}
