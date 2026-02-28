# Cargo Clearance Delay Prediction
# Logistic Regression + PCA


# Install packages if needed
required_packages <- c("caret", "ggplot2")
installed <- rownames(installed.packages())

for(pkg in required_packages){
  if(!(pkg %in% installed)){
    install.packages(pkg)
  }
}

library(caret)
library(ggplot2)


# 1. Load Dataset

data <- read.csv("data/cargo_delay_dataset.csv")

# Convert categorical variables
data$Documentation_Error <- as.factor(data$Documentation_Error)
data$Inspection_Required <- as.factor(data$Inspection_Required)
data$Clearance_Delay <- as.factor(data$Clearance_Delay)

# Remove missing values
data <- na.omit(data)

# ===============================
# 2. Train/Test Split
# ===============================
set.seed(123)

trainIndex <- createDataPartition(data$Clearance_Delay, p = 0.8, list = FALSE)
trainData <- data[trainIndex, ]
testData <- data[-trainIndex, ]

# ===============================
# 3. Logistic Regression Model
# ===============================
model <- glm(Clearance_Delay ~ Documentation_Error +
                                   Inspection_Required +
                                   Congestion_Index +
                                   Number_of_Containers +
                                   Weather_Index,
             data = trainData,
             family = binomial)

cat("\n===== MODEL SUMMARY =====\n")
print(summary(model))

# ===============================
# 4. Predictions
# ===============================
pred_prob <- predict(model, testData, type="response")
pred_class <- as.factor(ifelse(pred_prob > 0.5, 1, 0))

# ===============================
# 5. Model Evaluation
# ===============================
cat("\n===== CONFUSION MATRIX =====\n")
cm <- confusionMatrix(pred_class, testData$Clearance_Delay)
print(cm)

# ===============================
# 6. PCA Analysis
# ===============================
numeric_features <- trainData[, c("Congestion_Index", "Number_of_Containers", "Weather_Index")]

pca <- prcomp(numeric_features, scale. = TRUE)

cat("\n===== PCA SUMMARY =====\n")
print(summary(pca))

# PCA Plot
pca_df <- data.frame(pca$x)

ggplot(pca_df, aes(PC1, PC2)) +
  geom_point() +
  ggtitle("PCA of Cargo Operational Factors")

# ===============================
# 7. Feature Importance
# ===============================
cat("\n===== FEATURE IMPORTANCE =====\n")
importance <- abs(coef(model))
print(importance)

# ===============================
# 8. Save Model
# ===============================
saveRDS(model, "cargo_delay_model.rds")

cat("\nModel saved as cargo_delay_model.rds\n")