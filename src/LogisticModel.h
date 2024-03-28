#ifndef LogisticModel_h
#define LogisticModel_h

#include "common.h"

class LogisticModel {
public:
  arma::mat X;
  arma::vec y;
  double rho;
  int minIter;
  int maxIter;
  double absTol;
  double relTol;
  double overRelax;
  arma::uword n;
  arma::uword p;
  arma::vec coef;
  arma::vec response;
  int numIter = 0;
  bool isInit = false;
  bool isFitted = false;

  LogisticModel(double rho_, int minIter_, int maxIter_, double absTol_, double relTol_, double overRelax_): 
    rho(rho_), minIter(minIter_), maxIter(maxIter_), absTol(absTol_), relTol(relTol_), overRelax(overRelax_) {};

  void initModel(const arma::mat&, const arma::vec&);

  virtual void updateResponse(const arma::vec&, arma::vec&, double*);

  arma::vec updateAdmmCoef(const arma::vec&, const arma::vec&, const arma::vec&, double);

  void admmFit(const arma::vec&, double, double);
  
  void checkInit();

  void checkFitted();

  arma::vec getFittedProb();

  arma::vec getPredictProb(const arma::mat&);

  arma::vec getCoef();
};

#endif
