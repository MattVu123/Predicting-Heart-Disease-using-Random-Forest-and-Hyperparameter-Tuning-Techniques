# Heart disease prediction app
# 1.1 Load in packages
library(tidyverse)
library(tidymodels)   # packages for modeling and statistical analysis
library(tune)         # For hyperparemeter tuning
library(workflows)    # streamline process
library(tictoc)       # for timimg
library(ROCR)
library(themis)
library(modelr)
library(shiny)

# 1.2 load in the dataset
heart <- read.csv('heart.csv')
# Get summary of the data
skimr::skim(heart)

# 1.3 Perform some data cleaning:
# change integers to factors and ensure characters are factor variables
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

## 1.4 Perform data split
set.seed(1234)
train_test_split_data <- initial_split(heart_clean) # Split data into train and test data and create resamples for tuning
train_data <- training(train_test_split_data)
test_data <-  testing(train_test_split_data)

# ----------------------------------------------------------------------------------------------------------------------------------------

## 2. Build the model to tune and leave the tuning parameters empty
# Build the model to tune and leave the tuning parameters empty (Placeholder with the tune() function)
model_def_to_tune <- rand_forest(mode = "classification", 
                                 mtry = tune(),         # mtry is the number of predictors that will be randomly 
                                 #sampled at each split when creating the tree models.
                                 trees = tune(),        # trees is the number of trees contained in the ensemble.
                                 min_n =  tune())%>% # min_n is the minimum number of data points in a node 
  #that are required for the node to be split further. 
  set_engine("ranger") #  computational engine

# Use best hyperparameter combination from Bayesian search process with AUC = 0.9250 for the random forest model in the application
# mtry = 1, trees = 1228, min_n = 3
best_auc <- tibble(mtry = c(1), trees = c(1228), min_n = c(3), .config = c('Preprocessor1_Model08'))

# obtain final hyperparameter combination
final_rf <- finalize_model(
  model_def_to_tune,
  best_auc
)

## 3. Fit model on training data
set.seed(1234) 
# fit the model
model_fit <- fit(final_rf, HeartDisease ~ Age + Sex + ChestPainType + RestingBP + Cholesterol + FastingBS
                                              + RestingECG + MaxHR + ExerciseAngina + Oldpeak + ST_Slope, data = train_data)


# -------------------------------------------------------------------------------------------------------------------------------------

# 4. Create an application that will take in a .csv file containing the health information of patients and output which patients
# are at risk of heart disease
# Note: if you plan to test out the app, then use the ApplicationTesterFile.csv file


# Define UI for data upload app ----
ui <- fluidPage(
  
  # App title ----
  titlePanel("Heart Disease Prediction"),
  
  # Sidebar layout with input and output definitions ----
  sidebarLayout(
    
    # Sidebar panel for inputs ----
    sidebarPanel(
      
      # Input: Select a file ----
      fileInput("file1", "Choose CSV File",
                multiple = TRUE,
                accept = c(".csv"))
    ),
    
    # Main panel for displaying outputs ----
    mainPanel(
      # see patients
      titlePanel('PATIENTS AT RISK:'),
      # Output: Data file ----
      tableOutput("contents")
      
    ))
)

# Define server logic to read selected file ----
server <- function(input, output) {
  
  output$contents <- renderTable({
    
    # input$file1 will be NULL initially. After the user selects
    # and uploads a file, head of that data file by default,
    # or all rows if selected, will be shown.
    
    req(input$file1)
    
    # display the patients who are at risk of heart disease
    df <- read.csv(input$file1$datapath) %>%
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
      ) %>%
      add_predictions(model_fit) %>%
      select(Patient_Number, pred) %>%
      filter(
        pred == 'Yes'
      )
    
    return(df)
    
  })
  
}
# Run the app ----
# Uncomment the line below when you want to run the app and see what the app should look like
shinyApp(ui, server)

