#include <RcppArmadillo.h>
#include "LogisticModel.h"
#include "MilrModel.h"

RCPP_MODULE(LogisticModel) {
  Rcpp::class_<LogisticModel>("LogisticModel")
   .constructor<double, int, int, double, double>()
   .method("initModel", &LogisticModel::initModel)
   .method("AdmmFit", &LogisticModel::admmFit)
   .method("GetCoef", &LogisticModel::getCoef)
   .method("GetPredictProb", &LogisticModel::getPredictProb)
   .method("GetFittedProb", &LogisticModel::getFittedProb);
}

RCPP_MODULE(MilrModel) {
  Rcpp::class_<MilrModel>("MilrModel")
  .constructor<double, int, int, double, double>()
  .method("initModel", &MilrModel::initModel)
  .method("mleFit", &MilrModel::mleFit)
  .method("AdmmFit", &MilrModel::admmFit)
  .method("GetCoef", &MilrModel::getCoef)
  .method("GetPredictProb", &MilrModel::getPredictProb)
  .method("GetFittedProb", &MilrModel::getFittedProb)
  .method("GetFittedBagProb", &MilrModel::getFittedBagProb)
  .method("BagPredictProb", &MilrModel::getPredictBagProb)
  .method("GetLogLik", &MilrModel::getLogLik);
}
