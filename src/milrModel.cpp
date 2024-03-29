#include "common.h"
#include "MilrModel.h"

void MilrModel::initModel(const arma::mat& X_, const arma::vec& y_, const arma::vec& bag_) {
  this->X = X_;
  this->y = y_;
  this->bag = arma::conv_to<arma::uvec>::from(bag_);
  this->n = X_.n_rows;
  this->p = X_.n_cols;
  this->coef = arma::zeros(X_.n_cols + 1);
  
  uniBag = arma::sort(arma::unique(bag));
  bagField = arma::field<arma::uvec>(uniBag.n_elem);
  for (arma::uword i = 0; i < uniBag.n_elem; ++i) {
    bagField(i) = arma::find(bag == uniBag(i));
  }
  this->isInit = true;
};

void MilrModel::mleFit(const arma::vec& coefInit, double lambda, double alpha) {
  LogisticModel::checkInit();
  chk_mat(coefInit, "coefInit");

  numIter = 0;
  double eps = 1.0, W = 0.25;
  coef = coefInit;

  // X is normalized prior to data analysis
  // so XWX = W * sum(x^2) = W * (n-1)
  double XWX = W * ((double) n - 1.0);
  arma::vec coefNew(coefInit.n_elem), S(p);

  while ((eps > this->absTol) && (numIter < this->maxIter)) {
    ++numIter;
    
    this->probInstance = logit(X, coef);
    // To avoid coefficients diverging in order to achieve fitted probabilities of 0 or 1, 
    // when a probability is within 10^(-5) of 1, we set it to 1. 0 is treated similarly.
    this->probInstance.elem(arma::find(this->probInstance <= 1e-5)).zeros();
    this->probInstance.elem(arma::find(this->probInstance >= 1 - 1e-5)).ones();

    getCondInstanceProb();
    coefNew[0] = (arma::sum(y % this->condProb - this->probInstance) + XWX * coef[0]) / XWX;

    // Coordinate Descent
    S = X.t() * (y % this->condProb - this->probInstance);
    for (arma::uword k = 1; k < p+1; ++k) {
      double tmp = S[k-1] + XWX * coef[k];
      coefNew[k] = softThreshold(tmp, (double) n*lambda*alpha) / (XWX + lambda * (1.0 - alpha));
    }

    // if the relative difference is less than tol, stop iterating
    eps = arma::norm(coefNew - coef, 2.0) / arma::norm(coef, 2.0);
    coef = coefNew;
  }
  this->isFitted = true;
}

void MilrModel::getCondInstanceProb() {
  // bagProb is P(label of bag_i is 1) = 1-prod(1-p_ij)
  arma::vec bagProb = arma::ones<arma::vec>(this->probInstance.n_elem);
  for (arma::uword i =0; i < this->bagField.n_elem; ++i) {
    bagProb.elem(this->bagField(i)).fill(1 - prod(1.0 - this->probInstance.elem(bagField(i))));
  }
  
  this->condProb = this->probInstance;
  this->condProb.elem(arma::find(this->probInstance == 0.0)).zeros();
  arma::uvec nonZeroIdx = find(this->condProb > 0.0);
  this->condProb.elem(nonZeroIdx) /= bagProb.elem(nonZeroIdx);
  this->condProb.elem(arma::find_nonfinite(this->condProb)).ones();
}

arma::vec MilrModel::updateAdmmCoef(
    const arma::vec& z,
    const arma::vec& tau,
    const arma::vec& xty,
    double sumY
) {
  
  int i, iter = 0;
  double obj, objOld = 9999.0, nn = (double) X.n_rows;
  arma::vec zOld(z), eta(n), temp(p+1), grad(p+1), yy(n) , w(n), sqrtWeight(n), sumXTweight(p);
  arma::mat xSqrtWeight(n, p), hess = arma::zeros(p+1, p+1);
  
  for (i = 0; i < maxIter; ++i) {
    ++iter;
    temp = zOld - this->coef + tau;

    // initialize values to update
    eta = zOld(0) + X * zOld.subvec(1, p);
    this->probInstance = 1.0 / (1.0 + arma::exp(-arma::clamp(eta, MTHRESH, THRESH)));
    // To avoid coefficients diverging in order to achieve fitted probabilities of 0 or 1, 
    // when a probability is within 10^(-5) of 1, we set it to 1. 0 is treated similarly.
    this->probInstance.elem(arma::find(this->probInstance <= 1e-5)).zeros();
    this->probInstance.elem(arma::find(this->probInstance >= 1 - 1e-5)).ones();

    // update condProb
    getCondInstanceProb();
    yy = y % condProb;

    // get objective function value
    obj = -arma::dot(yy, eta) / nn - arma::sum(arma::log(arma::clamp(1.0-this->probInstance, 1e-5, 1.0-1e-5))) / nn + this->rho / 2.0 * std::pow(arma::norm(temp), 2.0);

    // get gradient
    grad(0) = arma::sum(this->probInstance) - arma::sum(yy);
    grad.subvec(1, p) = X.t() * (this->probInstance - yy);
    grad /= nn;
    grad += this->rho * temp;
    
    // get hessian
    w = this->probInstance % (1.0 - this->probInstance);
    sqrtWeight = arma::sqrt(w);
    xSqrtWeight = X;
    xSqrtWeight.each_col() %= sqrtWeight;
    sumXTweight = X.t() * w;
    hess(arma::span(1, p), arma::span(1, p)) = xSqrtWeight.t() * xSqrtWeight;
    hess(arma::span(1, p), 0) = sumXTweight;
    hess(0, arma::span(1, p)) = sumXTweight.t();
    hess(0, 0) = arma::sum(w);
    hess /= nn;
    hess.diag() += rho;

    // update zOld
    zOld -= arma::solve(hess, grad);

    // check if it's converged
    if (std::abs(obj - objOld)/obj < absTol) {
      break;
    }

    // update old values for next iteration
    objOld = obj;
  }
  Rcpp::Rcout << "Inner loop iteration count: " << iter << std::endl;
  return zOld;
}

void MilrModel::admmFit(
    const arma::vec& coefInit,
    double lambda,
    double alpha
) {
  LogisticModel::admmFit(coefInit, lambda, alpha);
}

void MilrModel::checkInit() {
  LogisticModel::checkInit();
}

void MilrModel::checkFitted() {
  LogisticModel::checkFitted();
}

arma::vec MilrModel::getFittedProb() {
  this->checkFitted();
  return logit(X, this->coef);
}

arma::vec MilrModel::getPredictProb(const arma::mat& newData) {
  this->checkFitted();
  return logit(newData, this->coef);
}

arma::vec MilrModel::getCoef() {
  return LogisticModel::getCoef();
}

arma::vec MilrModel::getFittedBagProb() {
  this->checkFitted();
  arma::vec instanceProb = logit(X, this->coef);
  arma::vec bagProb = arma::ones<arma::vec>(uniBag.n_elem);
  for (arma::uword i = 0; i < uniBag.n_elem; ++i) {
    bagProb(i) = 1.0 - arma::prod(1.0 - instanceProb(bagField(i)));
  }
  return bagProb;
}

arma::vec MilrModel::getPredictBagProb(const arma::mat& newData, const arma::vec& newDataBag) {
  this->checkFitted();
  arma::vec predictInstanceProb = logit(newData, this->coef);
  arma::uvec bag2 = arma::conv_to<arma::uvec>::from(newDataBag);
  arma::uvec uniBag2 = arma::sort(arma::unique(bag2)), idx;
  arma::vec predictBagProb(uniBag2.n_elem);
  for (arma::uword i = 0; i < uniBag2.n_elem; ++i) {
    arma::uvec idx = arma::find(bag2 == uniBag2(i));
    predictBagProb(i) = 1.0 - arma::prod(1.0 - predictInstanceProb(idx));
  }
  return predictBagProb;
}

double MilrModel::getLogLik(const arma::vec& coef_) {
  arma::vec instanceProb = logit(X, coef_);
  double logLik = 0.0, prob = 0.0;
  arma::uword firstIdx = 0;
  for (arma::uword i = 0; i < uniBag.n_elem; ++i) {
    firstIdx = bagField(i)(0);
    prob = std::min(1.0 - 1e-16, std::max(1e-16, 1.0 - arma::prod(1.0 - instanceProb(bagField(i)))));
    if (y(firstIdx) == 0) {
      logLik += std::log(1.0 - prob);
    } else {
      logLik += std::log(prob);
    }
  }
  return logLik;
}
