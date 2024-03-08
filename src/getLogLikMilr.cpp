#include "common.h"

// [[Rcpp::export]]
double getLogLikMilr(const arma::vec& beta, const arma::vec& y, 
                     const arma::mat& X, const arma::vec& bag) {
  chk_mat(beta, "beta");
  chk_mat(y, "y");
  chk_mat(X, "X");
  chk_mat(bag, "bag");
  
  arma::uvec bag2 = arma::conv_to<arma::uvec>::from(bag);
  arma::uvec uniBag = arma::sort(arma::unique(bag2)), idx;
  
  double logLikMilr = 0;
  for (arma::uword i = 0; i < uniBag.n_elem; ++i) {
    arma::uvec idx = arma::find(bag2 == uniBag(i));
    double prob = std::min(1 - 1e-16, std::max(1e-16, 1 - prod(1.0 - logit(X.rows(idx), beta))));
    logLikMilr += y(idx(0)) * std::log(prob) + (1 - y(idx(0))) * std::log(1 - prob);
  }
  return logLikMilr;
}
