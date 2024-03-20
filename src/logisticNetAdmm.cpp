#include "common.h"

const double MTHRESH = -30.0;
const double THRESH = 30.0;

void updateCoef(
    const arma::vec& coef,
    const arma::vec& z,
    arma::vec& zNew,
    const arma::mat& X,
    const arma::vec& y,
    const arma::vec& tau,
    double rho,
    const arma::vec& xty,
    double sum_y,
    int maxit,
    double absTol
) {
  int iter = 0, n = X.n_rows, p = X.n_cols;
  double obj, objOld = 9999.0, nn = (double) X.n_rows;
  arma::vec zOld(z), eta(n), phat(n), w(n), sqrt_w(n);
  arma::mat xw(n, p), hess = arma::zeros(p+1, p+1);
  arma::vec temp(p+1), grad(p+1), sum_XW(p);
  
  while (true) {
    // initialize values to update
    eta = zOld(0) + X * zOld.subvec(1, p);
    phat = 1.0 / (1.0 + arma::exp(-arma::clamp(eta, MTHRESH, THRESH)));
    temp = zOld - coef + tau;
    
    // get objective function value
    obj = -arma::dot(y, eta) - arma::sum(arma::log(1.0-phat)) + rho / 2.0 * std::pow(arma::norm(temp), 2.0);
    obj /= nn;
    
    // get gradient
    grad(0) = arma::sum(phat) - sum_y;
    grad.subvec(1, p) = X.t() * phat - xty;
    grad += rho * temp;

    // get hessian
    w = phat % (1.0 - phat);
    sqrt_w = arma::sqrt(w);
    xw = X;
    xw.each_col() %= sqrt_w;
    sum_XW = X.t() * w;
    hess(arma::span(1, p), arma::span(1, p)) = xw.t() * xw;
    hess(arma::span(1, p), 0) = sum_XW;
    hess(0, arma::span(1, p)) = sum_XW.t();
    hess(0, 0) = arma::sum(w);
    hess.diag() += rho;

    // update zNew
    zNew = zOld - arma::solve(hess / nn, grad) / nn;

    // check if it's converged
    if ((std::abs(obj - objOld)/obj < absTol) || (iter > maxit)) {
      break;
    }

    // update old values for next iteration
    zOld = zNew;
    objOld = obj;
  }
}

// [[Rcpp::export]]
Rcpp::List logisticNetFit(
    const arma::mat& X,
    const arma::vec& y,
    const arma::vec& coefInit,
    double lambda,
    double alpha = 1.0,
    double rho = 1.0,
    int maxit = 500,
    double absTol = 1e-3,
    double relTol = 1e-4
) {
  chk_mat(X, "X");
  chk_mat(y, "y");
  chk_mat(coefInit, "coefInit");

  int n = X.n_rows, p = X.n_cols, iter = 0, minit = 3, j;
  
  double gamma = lambda * (1.0 - alpha) + rho;
  double threshold = lambda * alpha / gamma;
  double sqrt_n = sqrt(n), epsPrimary, epsDual;
  arma::vec coef(coefInit), z = arma::zeros(p+1), zNew = arma::zeros(p+1);
  arma::vec tau = arma::zeros(p+1), temp(p+1), xty = X.t() * y;
  double sum_y = arma::sum(y);

  bool converged = false;
  while (((iter < maxit) && !converged) || (iter <= minit)) {
    iter++;

    // update zNew
    updateCoef(coef, z, zNew, X, y, tau, rho, xty, sum_y, maxit, absTol);

    // update coef
    temp = (zNew + tau) * rho / gamma;
    coef.zeros();
    coef(0) = zNew(0);
    for (j = 1; j < p+1; ++j) {
      if (temp(j) > threshold) {
        coef(j) = temp(j) - threshold;
      } else if (temp(j) < -threshold) {
        coef(j) = temp(j) + threshold;
      }
    }

    // update tau
    tau += zNew - coef;

    // check convergence
    epsPrimary = sqrt_n * absTol + relTol * std::max(arma::norm(coef), arma::norm(zNew));
    epsDual = sqrt_n * absTol + relTol * rho * arma::norm(tau);
    converged = ((arma::norm(coef - zNew) < epsPrimary) && (rho * arma::norm(zNew - z) < epsDual));

    // update z
    z = zNew;
  }

  return Rcpp::List::create(
    Rcpp::Named("coef") = coef,
    Rcpp::Named("niter") = iter,
    Rcpp::Named("converged") = converged
  );
}
