#ifndef common_h
#define common_h

#include <RcppArmadillo.h>

const double MTHRESH = -30.0;
const double THRESH = 30.0;

void chk_mat(const arma::mat& x, const std::string& varName);
arma::vec logit(const arma::mat& X, const arma::vec& beta);

inline int sgn(double val) {
  return (val > 0.0) - (val < 0.0);
}

inline double softThreshold(double b, double lambda) {
  return (std::abs(b) < lambda) ? 0.0 : sgn(b)*(std::abs(b) - lambda);
}

#endif
