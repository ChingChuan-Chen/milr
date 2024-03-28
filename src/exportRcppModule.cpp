#include <RcppArmadillo.h>
#include "LogisticModel.h"
#include "MilrModel.h"

RCPP_MODULE(LogisticModel) {
  Rcpp::class_<LogisticModel>("LogisticModel")
   .constructor<double, int, int, double, double, double>()
   .method("InitModel", &LogisticModel::initModel)
   .method("AdmmFit", &LogisticModel::admmFit)
   .method("GetCoef", &LogisticModel::getCoef)
   .method("GetPredictProb", &LogisticModel::getPredictProb)
   .method("GetFittedProb", &LogisticModel::getFittedProb);
}

RCPP_MODULE(MilrModel) {
  Rcpp::class_<MilrModel>("MilrModel")
  .constructor<double, int, int, double, double, double>()
  .method("InitModel", &MilrModel::initModel)
  .method("MleFit", &MilrModel::mleFit)
  .method("AdmmFit", &MilrModel::admmFit)
  .method("GetCoef", &MilrModel::getCoef)
  .method("GetPredictProb", &MilrModel::getPredictProb)
  .method("GetFittedProb", &MilrModel::getFittedProb)
  .method("GetFittedBagProb", &MilrModel::getFittedBagProb)
  .method("BagPredictProb", &MilrModel::getPredictBagProb)
  .method("GetLogLik", &MilrModel::getLogLik);
}
