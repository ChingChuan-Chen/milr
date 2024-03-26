#include "LogisticModel.h"

void LogisticModel::initModel(const arma::mat& X_, const arma::vec& y_) {
  this->X = X_;
  this->y = y_;
  this->response = y_;
  this->n = X_.n_rows;
  this->p = X_.n_cols;
  this->coef = arma::zeros(X_.n_cols + 1);
  this->isInit = true;
};

void LogisticModel::updateResponse(const arma::vec& coefInput, arma::vec& xTresponse, double* sumResponse) {}

void LogisticModel::updateAdmmCoef(
    arma::vec& zNew,
    const arma::vec& tau,
    const arma::vec& xTresponse,
    double sumResponse
) {
  int iter = 0;
  double obj, objOld = 9999.0, nn = (double) X.n_rows;
  arma::vec zOld(zNew), eta(n), phat(n), w(n), sqrtWeight(n);
  arma::mat xSqrtWeight(n, p), hess = arma::zeros(p+1, p+1);
  arma::vec temp(p+1), grad(p+1), sumXTweight(p);

  while (true) {
    // initialize values to update
    eta = zOld(0) + X * zOld.subvec(1, p);
    phat = 1.0 / (1.0 + arma::exp(-arma::clamp(eta, MTHRESH, THRESH)));
    temp = zOld - coef + tau;

    // get objective function value
    obj = -arma::dot(y, eta) - arma::sum(arma::log(1.0-phat)) + rho / 2.0 * std::pow(arma::norm(temp), 2.0);
    obj /= nn;

    // get gradient
    grad(0) = arma::sum(phat) - sumResponse;
    grad.subvec(1, p) = X.t() * phat - xTresponse;
    grad += rho * temp;

    // get hessian
    w = phat % (1.0 - phat);
    sqrtWeight = arma::sqrt(w);
    xSqrtWeight = X;
    xSqrtWeight.each_col() %= sqrtWeight;
    sumXTweight = X.t() * w;
    hess(arma::span(1, p), arma::span(1, p)) = xSqrtWeight.t() * xSqrtWeight;
    hess(arma::span(1, p), 0) = sumXTweight;
    hess(0, arma::span(1, p)) = sumXTweight.t();
    hess(0, 0) = arma::sum(w);
    hess.diag() += rho;

    // update zNew
    zNew = zOld - arma::solve(hess / nn, grad) / nn;

    // check if it's converged
    if ((std::abs(obj - objOld)/obj < absTol) || (iter > maxIter)) {
      break;
    }

    // update old values for next iteration
    zOld = zNew;
    objOld = obj;
  }
}

void LogisticModel::admmFit(
  const arma::vec& coefInit,
  double lambda,
  double alpha
) {
  checkInit();
  chk_mat(X, "X");
  chk_mat(y, "y");
  chk_mat(coefInit, "coefInit");

  int j;

  double gamma = lambda * (1.0 - alpha) + rho;
  double threshold = lambda * alpha / gamma;
  double sqrtN = sqrt( (double) n), epsPrimary, epsDual;
  coef = coefInit;
  arma::vec zOld = arma::zeros(p+1), zNew = arma::zeros(p+1);
  arma::vec tau = arma::zeros(p+1), temp(p+1), xTresponse = X.t() * response;
  double sumResponse = arma::sum(response);

  bool converged = false;
  while (((numIter < maxIter) && !converged) || (numIter <= minIter)) {
    numIter++;

    // update response
    this->updateResponse(zNew, xTresponse, &sumResponse);

    // update zNew
    this->updateAdmmCoef(zNew, tau, xTresponse, sumResponse);

    // update coef
    temp = (zNew + tau) * rho / gamma;
    coef.zeros();
    coef(0) = zNew(0);
    for (j = 1; j < (int) p+1; ++j) {
      coef(j) = softThreshold(temp(j), threshold);
    }

    // update tau
    tau += zNew - coef;

    // check convergence
    epsPrimary = sqrtN * absTol + relTol * std::max(arma::norm(coef), arma::norm(zNew));
    epsDual = sqrtN * absTol + relTol * rho * arma::norm(tau);
    converged = ((arma::norm(coef - zNew) < epsPrimary) && (rho * arma::norm(zNew - zOld) < epsDual));

    // update z
    zOld = zNew;
  }
  this->isFitted = true;
}

void LogisticModel::checkInit() {
  if (!isInit) {
    Rcpp::stop("Model is not initialized!\n");
  }
}

void LogisticModel::checkFitted() {
  if (!isFitted) {
    Rcpp::stop("Model is not fitted!\n");
  }
}

arma::vec LogisticModel::getFittedProb() {
  this->checkFitted();
  return logit(X, coef);
}

arma::vec LogisticModel::getPredictProb(const arma::mat& newData) {
  this->checkFitted();
  chk_mat(newData, "newData");
  if (newData.n_cols != p) {
    Rcpp::stop("The number of rows of newData must be equal to " + std::to_string(p) + "!\n");
  }
  return logit(newData, coef);
}

arma::vec LogisticModel::getCoef() {
  this->checkFitted();
  return coef;
}

