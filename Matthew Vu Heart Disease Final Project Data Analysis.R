# This is the data analysis, modeling, tuning, and testing script
# 1. Datasource:
# The dataset that will be used for training and testing the model is titled: "Heart Failure Prediction Dataset" by 
# kaggle user FEDESORIANO. The link to the kaggle dataset is https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction.  
# The dataset is a collection of anonymous patient records provided by four sources: Dr. Andras Janosi from the Hungarian Institute of 
# Cardiology, Budapest; Dr. William Steinbrunn from the University Hospital, Zurich; Dr. Matthias Pfisterer from the University Hospital, 
# Basel; and Dr. Robert Detrano from the V.A. Medical Center, Long Beach, and the Cleveland Clinic Foundation. 

# 1.1 Data Reputability
# The data collection process is unknown.  However, given that the dataset comes from doctors of reputable places, the dataset will be used
# as a basis for heart disease prediction.

# 1.2 Goal: 
# The data mining objective we can accomplish using this data is to create an application that can predict heart disease
# in patients given their health related conditions
# Note, this does not replace a full diagnosis of heart disease.  
# this serves to provide another means of aiding the effort of the early detection of heart disease
# because patients often do not know if they 
# should go see a doctor.  Also the app helps doctors automatically know which of their patients is at risk of heart disease.
# The model in this application to make predictions will be a random forest forest with tuned hyperparameters
# The process of creating, tuning, and evaluating the model for use in the application is listed in this program.

# 1.3 Analytic Problem: Accurately predict whether a patient does or does not have heart disease.

#1.4 load in packages
library(tidyverse)
library(tidymodels)   # packages for modeling and statistical analysis
library(tune)         # For hyperparemeter tuning
library(workflows)    # streamline process
library(tictoc)       # for timimg
library(ROCR)
library(themis)
library(modelr)
library(shiny)

# 1.5 load in the dataset
heart <- read.csv('heart.csv')
# Get summary of the data
skimr::skim(heart)

# ----------------------------------------------------------------------------------------------------------------------------------

# 2. Data Preparation

# 2.1 Perform some data cleaning:
## By changing INTs to factors and recoding values for better comprehension
heart_clean <- heart %>%
  # change the HeartDisease to a binary factor
  mutate(
    HeartDisease = as.factor(if_else(
      condition = HeartDisease == 1, 
      true = 'Yes',
      false = 'No'
    )),
    # Change set to a factor
    Sex = as.factor(Sex),
    # Chance ChestPainType to a factor
    ChestPainType = as.factor(ChestPainType),
    # Change fasting blood sugar to a binary factor per data dictionary
    FastingBS = as.factor(if_else(
      condition = FastingBS == 1,
      true = '> 120 mg/dl',
      false = 'otherwise'
    )),
    # change to factor
    RestingECG = as.factor(RestingECG),
    ExerciseAngina = as.factor(if_else(
      condition = ExerciseAngina == 'Y',
      true = 'Yes',
      false = 'No'
    )),
    ST_Slope = as.factor(ST_Slope)
  )

# The reason for the data value recoding is to help make the data self-documenting and be more user friendly

## 2.2 Check for class imbalance
round(prop.table(table(heart_clean$HeartDisease)), 2) # no class imbalance
# 0.45 No, 0.55 Yes -> pretty good

# -------------------------------------------------------------------------------------------------------------

# 3 Perform data split
set.seed(1234)
# 75 percent training and 25 percent test set
train_test_split_data <- initial_split(heart_clean) # Split data into train and test data and create resamples for tuning
train_data <- training(train_test_split_data)
test_data <-  testing(train_test_split_data)
# create resammples for hyperparameter tuning
folds <- vfold_cv(train_data, v = 5)

# ------------------------------------------------------------------------------------------------------------

# 4. DEFAULT RANDOM FOREST MODEL CREATION and EvALUATION

## 4.1 Build default model Specifications
model_spec_default <- rand_forest(mode = "classification")%>%set_engine("ranger", verbose = TRUE) # Build the model (generate the specifications of the model) 

## 4.2 Fit model on training data with default hyperparameters
set.seed(1234) 
# fit the model
model_fit_default <- model_spec_default%>%fit(HeartDisease ~ Age + Sex + ChestPainType + RestingBP + Cholesterol + FastingBS
                                                + RestingECG + MaxHR + ExerciseAngina + Oldpeak + ST_Slope, train_data)

## 4.3 Show the configuration of the fitted model
model_fit_default

## 4.4 Predict on test data
set.seed(1234)
default_pred <- predict(model_fit_default, test_data)

## 4.5 View the confusion matrix
default_confusion_matrix <- table(predicted = default_pred$.pred_class, actual = test_data$HeartDisease)
print('Confusion Matrix:')
print(default_confusion_matrix)

## 4.6 Calculate probability of getting heart disease
set.seed(1234)
default_pred_prob <- predict(model_fit_default, test_data, type = 'prob')
default_pred_prob_2 <- prediction(default_pred_prob$.pred_Yes, test_data$HeartDisease)

## 4.7 Calculate AUC
default_auc <- performance(default_pred_prob_2, 'auc')
default_auc <- unlist(slot(default_auc, 'y.values'))
default_auc

## 4.8 Plot ROC curve with AUC
default_roc <- performance(default_pred_prob_2, "tpr", "fpr")
plot(default_roc,
     colorize = T,
     main = 'ROC Curve',
     ylab = 'Sensitivity(TPR)',
     xlab = '1 - Specificity (FPR)')
abline(a = 0, b = 1)
legend(0.6, 0.2, default_auc, title = "AUC", cex = 1.2)

# The Random Forest Model with default hyperparameters(trees = 500, mtry = 3, min_n = 1) yields an AUC value against the test set of
# AUC = 0.9211

# --------------------------------------------------------------------------------------------------------------------------------------

# 5. HYPERPARAMETER TUNING PREPARATION

## 5.1. Build the model to tune and leave the tuning parameters empty
# Build the model to tune and leave the tuning parameters empty (Placeholder with the tune() function)
model_def_to_tune <- rand_forest(mode = "classification", 
                                 mtry = tune(),         # mtry is the number of predictors that will be randomly 
                                 #sampled at each split when creating the tree models.
                                 trees = tune(),        # trees is the number of trees contained in the ensemble.
                                 min_n =  tune())%>% # min_n is the minimum number of data points in a node 
  #that are required for the node to be split further. 
  set_engine("ranger") #  computational engine

## 5.2 Build recipe with formula
rec <- recipe(HeartDisease ~ Age + Sex + ChestPainType + RestingBP + Cholesterol + FastingBS
              + RestingECG + MaxHR + ExerciseAngina + Oldpeak + ST_Slope, 
              data = train_data)

## 5.3 Build workflow
# Build the workflow object
model_wflow <-
  workflow() %>%
  add_model(model_def_to_tune) %>%
  add_recipe(rec)

## 5.4 Get info on all possible tunable arguments
tune_args(model_wflow)

## 5.5 Finalize the hyperparameter set to be tuned
# Which parameters have been collected?
HP_set <- parameters(model_wflow)
HP_set

## 5.6 Update the parameters which depends on the data (in our case mtry)
without_output <- select(train_data, -HeartDisease)
HP_set <- finalize(HP_set, without_output)
HP_set

# ----------------------------------------------------------------------------------------------------------------------------------------

# 6. HYPERPARAMETER TUNING USING GRID SEARCH METHOD AND MODEL EVALUATION

## 6.1 create grid of hyperparameter combinations
set.seed(1234)
results_grid_search <- tune_grid(
  model_wflow,                       # Model workflow defined above
  resamples = folds,                 # Resamples defined obove
  param_info = HP_set,               # HP Parmeter to be tuned (defined above) 
  grid = 10,                         # number of candidate parameter sets to be created automatically
  metrics = metric_set(roc_auc),     # metric
  control = control_grid(save_pred = TRUE, verbose = TRUE) # controle the tuning process
)

## 6.2 select the best hyperparameter value combination using the AUC metric
set.seed(1234)
grid_best_auc <- select_best(results_grid_search, "roc_auc", maximize = TRUE)

# 6.3 obtain final hyperparameter combination
grid_final_rf <- finalize_model(
  model_def_to_tune,
  grid_best_auc
)

# 6.4 view best hyperparameter combination from the grid search method
grid_final_rf

## 6.5 build a brand-new fitted tuned model using the best hyperparameter value combination from grid search method and the 
# 75 percent training data
set.seed(1234)
grid_tuned_model <- fit(grid_final_rf, HeartDisease ~ Age + Sex + ChestPainType + RestingBP + Cholesterol + FastingBS
                        + RestingECG + MaxHR + ExerciseAngina + Oldpeak + ST_Slope, data = train_data)

## 6.7 Show the configuration of the fitted tuned model
grid_tuned_model

## 6.8 Predict on test data
set.seed(1234)
grid_search_pred <- predict(grid_tuned_model, test_data)

## 6.9 View the confusion matrix
grid_search_confusion_matrix <- table(predicted = grid_search_pred$.pred_class, actual = test_data$HeartDisease)
print('Confusion Matrix:')
print(grid_search_confusion_matrix)

## 6.10 Calculate probability of heart disease
set.seed(1234)
grid_search_pred_prob <- predict(grid_tuned_model, test_data, type = 'prob')
grid_search_pred_prob_2 <- prediction(grid_search_pred_prob$.pred_Yes, test_data$HeartDisease)


## 6.11 Calculate AUC
set.seed(1234)
grid_search_auc <- performance(grid_search_pred_prob_2, 'auc')
grid_search_auc <- unlist(slot(grid_search_auc, 'y.values'))
grid_search_auc

## 6.12 Ploc ROC curve
grid_search_roc <- performance(grid_search_pred_prob_2, "tpr", "fpr")
plot(grid_search_roc,
     colorize = T,
     main = 'ROC Curve',
     ylab = 'Sensitivity(TPR)',
     xlab = '1 - Specificity (FPR)')
abline(a = 0, b = 1)
legend(0.6, 0.2, grid_search_auc, title = "AUC", cex = 1.2)

# The Random Forest Model with the best hyperparameters (mtry = 3, trees = 1668, min_n = 18) from the grid search process 
# yields an AUC value against the test set of
# AUC = 0.9235

# ------------------------------------------------------------------------------------------------------------------------------------

# 7. HYPERPARAMETER TUNING USING BAYESIAN SEARCH METHOD AND MODEL EVALUATION

## 7.1 start bayesian search process
set.seed(1234)
results_bayes_search <- tune_bayes(
  model_wflow,                       # workflows object defined above 
  resamples = folds,                 # rset() object defined above
  param_info = HP_set,               # HP set defined above (updated HP set)
  initial = 5,                       # here you could also use the results of the Grid Search
  iter = 10,                          # max number of search iterations
  metrics = metric_set(roc_auc),     # to optimize for the roc_auc metric
  control = control_bayes(no_improve = 8,   # cutoff for the number of iterations without better results.
                          save_pred = TRUE, # output of sample predictions should be saved
                          verbose = TRUE) 
)


## 7.2 select the best hyperparameter value combination using the AUC metric
set.seed(1234)
bayes_best_auc <- select_best(results_bayes_search, "roc_auc", maximize = TRUE)

# 7.3 obtain model with the best hyperparameter combination
bayes_final_rf <- finalize_model(
  model_def_to_tune,
  bayes_best_auc
)

# 7.4 display best hyperparameter combination
bayes_final_rf


## 7.5 build a brand-new fitted tuned model using the best hyperparameter value combination from bayesian search method and the 75 percent
# training data
set.seed(1234)
bayes_tuned_model <- fit(bayes_final_rf, HeartDisease ~ Age + Sex + ChestPainType + RestingBP + Cholesterol + FastingBS
                         + RestingECG + MaxHR + ExerciseAngina + Oldpeak + ST_Slope, data = train_data)


## 7.6 Show the configuration of the fitted tuned model
bayes_tuned_model


## 7.7 Predict on test data
set.seed(1234)
bayes_search_pred <- predict(bayes_tuned_model, test_data)

## 7.8 View the confusion matrix
bayes_search_confusion_matrix <- table(predicted = bayes_search_pred$.pred_class, actual = test_data$HeartDisease)
print('Confusion Matrix:')
print(bayes_search_confusion_matrix)

## 7.9 Calculate probability of heart disease
set.seed(1234)
bayes_search_pred_prob <- predict(bayes_tuned_model, test_data, type = 'prob')
bayes_search_pred_prob_2 <- prediction(bayes_search_pred_prob$.pred_Yes, test_data$HeartDisease)

## 7.10 Calculate AUC
set.seed(1234)
bayes_search_auc <- performance(bayes_search_pred_prob_2, 'auc')
bayes_search_auc <- unlist(slot(bayes_search_auc, 'y.values'))
bayes_search_auc

## 7.11 Plot ROC curve
bayes_search_roc <- performance(bayes_search_pred_prob_2, "tpr", "fpr")
plot(bayes_search_roc,
     colorize = T,
     main = 'ROC Curve',
     ylab = 'Sensitivity(TPR)',
     xlab = '1 - Specificity (FPR)')
abline(a = 0, b = 1)
legend(0.6, 0.2, bayes_search_auc, title = "AUC", cex = 1.2)

# The Random Forest Model with the best hyperparameters (mtry = 1, trees = 1228, min_n = 3) from the Bayesian search process 
# yields an AUC value against the test set of
# AUC = 0.9250

# As you can see from the AUC metrics, the Bayesian search process yields a model with the best 
# predictive performance of an AUC value of 0.9250.  Therefore, the model with hyperparameters mtry = 1, trees = 1228, min_n = 3, and
# trained against the training data will be used as the final model in the application.

# -------------------------------------------------------------------------------------------------------------------------------------

# End
