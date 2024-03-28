#include "common.h"
#include "MilrModel.h"

void MilrModel::initModel(const arma::mat& X_, const arma::vec& y_, const arma::vec& bag_) {
  this->X = X_;
  this->y = y_;
  this->bag = arma::conv_to<arma::uvec>::from(bag_);
  this->response = y_;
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

    getCondInstanceProb(coef);
    coefNew[0] = (arma::sum(y % condProb - probInstance) + XWX * coef[0]) / XWX;

    // Coordinate Descent
    S = X.t() * (y % condProb - probInstance);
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

void MilrModel::getCondInstanceProb(const arma::vec& coefInput) {
  probInstance = logit(X, coefInput);
  // To avoid coefficients diverging in order to achieve fitted probabilities of 0 or 1, 
  // when a probability is within 10^(-5) of 1, we set it to 1. 0 is treated similarly.
  probInstance.elem(arma::find(probInstance <= 1e-5)).zeros();
  probInstance.elem(arma::find(probInstance >= 1 - 1e-5)).ones();

  // bagProb is P(label of bag_i is 1) = 1-prod(1-p_ij)
  arma::vec bagProb = arma::ones<arma::vec>(probInstance.n_elem);
  for (arma::uword i =0; i < bagField.n_elem; ++i) {
    bagProb.elem(bagField(i)).fill(1 - prod(1.0 - probInstance.elem(bagField(i))));
  }
  
  condProb = probInstance;
  condProb.elem(arma::find(probInstance == 0.0)).zeros();
  arma::uvec nonZeroIdx = find(condProb > 0.0);
  condProb.elem(nonZeroIdx) /= bagProb.elem(nonZeroIdx);
  condProb.elem(arma::find_nonfinite(condProb)).ones();
}

void MilrModel::updateResponse(const arma::vec& coefInput, arma::vec& xTresponse, double* sumResponse) {
  getCondInstanceProb(coefInput);
  response = y % condProb;
  xTresponse = X.t() * response;
  *sumResponse = arma::sum(response);
}

arma::vec MilrModel::updateAdmmCoef(
    const arma::vec& zNew,
    const arma::vec& tau,
    const arma::vec& xTresponse,
    double sumResponse
) {
  return LogisticModel::updateAdmmCoef(zNew, tau, xTresponse, sumResponse);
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
