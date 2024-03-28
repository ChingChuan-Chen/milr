#ifndef MilrModel_h
#define MilrModel_h

#include "common.h"
#include "LogisticModel.h"

class MilrModel: public LogisticModel {
public:
  arma::uvec bag;
  arma::uvec uniBag;
  arma::field<arma::uvec> bagField;
  arma::vec condProb;
  arma::vec probInstance;
  
  MilrModel(
    double rho_,
    int minIter_,
    int maxIter_,
    double absTol_, 
    double relTol_, 
    double overRelax_
  ): LogisticModel { rho_, minIter_, maxIter_, absTol_, relTol_, overRelax_ } {};
  
  void initModel(const arma::mat&, const arma::vec&, const arma::vec&);

  void mleFit(const arma::vec&, double, double);

  void getCondInstanceProb(const arma::vec&);

  virtual void updateResponse(const arma::vec&, arma::vec&, double*) override;

  arma::vec updateAdmmCoef(const arma::vec&, const arma::vec&, const arma::vec&, double);

  void admmFit(const arma::vec&, double, double);
  
  void checkInit();

  void checkFitted();

  arma::vec getFittedProb();

  arma::vec getPredictProb(const arma::mat&);

  arma::vec getCoef();
  
  arma::vec getFittedBagProb();
  
  arma::vec getPredictBagProb(const arma::mat&, const arma::vec&);
  
  double getLogLik(const arma::vec&);
};

#endif
