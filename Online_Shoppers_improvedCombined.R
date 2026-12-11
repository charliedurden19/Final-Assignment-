# =====================================================================
# ONLINE SHOPPERS PURCHASE PREDICTION — COMPLETE PROJECT
# University Machine Learning and Deep Learning project
#
# This single script combines:
# 1. Package checks
# 2. Data loading and audit
# 3. Exploratory data analysis
# 4. Stratified train/validation/test split
# 5. Logistic regression (GLM)
# 6. Linear discriminant analysis (LDA)
# 7. Random forest
# 8. Multilayer perceptron (MLP)
# 9. Test metrics, confusion counts and plots
# 10. PageValues sensitivity analysis
#
# HOW TO USE:
# - Keep this script in the project root.
# - Keep the CSV at data/online_shoppers_intention.csv.
# - Open the .Rproj file in RStudio, then run this entire script.
# - Run Install_packages.R first if package installation is needed.
#
# IMPORTANT:
# The MLP requires Keras 3 + TensorFlow. Setup instructions are in README.md.
# This script has been prepared but must be run in your RStudio environment
# to verify local package/backend compatibility and generate real results.
# =====================================================================
rm(list = ls())
set.seed(42)
# ---- 0. Check packages ----
cran_packages <- c("tidyverse", "MASS", "ranger", "pROC", "PRROC")
missing <- cran_packages[
!vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing)) {
stop(
"Missing package(s): ", paste(missing, collapse = ", "),
". Run Install_packages.R first, then restart RStudio."
)
}
if (!requireNamespace("keras3", quietly = TRUE)) {
stop(
"Package 'keras3' is required for the neural network. ",
"Run Install_packages.R, configure TensorFlow as described in README.md, ",
"then restart RStudio."
)
}
library(tidyverse)
library(MASS)
library(ranger)
library(pROC)
library(PRROC)
library(keras3)
set.seed(42)
keras3::set_random_seed(42)
# ---- 1. Create output folders and confirm dataset ----
dir.create("figures", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)
dir.create("models", showWarnings = FALSE)
data_path <- file.path("data", "online_shoppers_intention.csv")
if (!file.exists(data_path)) {
stop(
"Dataset not found at ", data_path,
". Keep online_shoppers_intention.csv inside the project's data folder ",
"and run this script from the RStudio project root."
)
}
# =====================================================================
# EXPLORATORY DATA ANALYSIS
# =====================================================================
shoppers <- read.csv(data_path, stringsAsFactors = FALSE)
# Check the dataset before changing anything.
cat("\nDATA DIMENSIONS\n")
Page 1
print(dim(shoppers))
cat("\nCOLUMN TYPES\n")
str(shoppers)
cat("\nMISSING VALUES BY COLUMN\n")
print(colSums(is.na(shoppers)))
cat("\nDUPLICATED ROWS\n")
cat(sum(duplicated(shoppers)), "\n")
cat("\nTARGET COUNTS\n")
print(table(shoppers$Revenue))
cat("\nTARGET PROPORTIONS\n")
print(round(prop.table(table(shoppers$Revenue)), 4))
# Save an audit summary for the report.
audit <- tibble(
measure = c("Rows", "Columns", "Missing cells", "Duplicated rows",
"Purchase sessions", "Non-purchase sessions"),
value = c(
nrow(shoppers),
ncol(shoppers),
sum(is.na(shoppers)),
sum(duplicated(shoppers)),
sum(shoppers$Revenue %in% TRUE),
sum(shoppers$Revenue %in% FALSE)
)
)
write.csv(audit, "results/data_audit.csv", row.names = FALSE)
# The analysis follows the written report and excludes four anonymised
# code-like predictors: OperatingSystems, Browser, Region and TrafficType.
# They are not intrinsically unusable; this is a modelling decision to be
# discussed as a limitation and could be tested in a further analysis.
excluded_predictors <- c("OperatingSystems", "Browser", "Region", "TrafficType")
required_columns <- c("Revenue", "Month", "VisitorType", "Weekend",
"Administrative", "Administrative_Duration",
"Informational", "Informational_Duration",
"ProductRelated", "ProductRelated_Duration",
"BounceRates", "ExitRates", "PageValues", "SpecialDay")
if (!all(required_columns %in% names(shoppers))) {
stop("The CSV does not contain the columns expected by this project.")
}
# Convert target and categorical predictors to factors.
shoppers <- shoppers %>%
mutate(
Revenue = factor(ifelse(Revenue, "Yes", "No"), levels = c("No", "Yes")),
Month = factor(Month),
VisitorType = factor(VisitorType),
Weekend = factor(Weekend)
)
# Keep all rows, including exact duplicates. The dataset has no session ID,
# so identical rows cannot safely be assumed to be duplicate records.
# Report the duplicate count transparently.
write.csv(
tibble(duplicated_rows = sum(duplicated(shoppers)),
duplicate_policy = "Retained: no session identifier to establish duplication"),
"results/duplicate_policy.csv",
row.names = FALSE
)
# Target distribution.
p1 <- ggplot(shoppers, aes(x = Revenue, fill = Revenue)) +
geom_bar(show.legend = FALSE) +
labs(title = "Purchase versus no purchase",
x = "Session outcome", y = "Number of sessions") +
theme_minimal(base_size = 12)
ggsave("figures/response_bar.png", p1, width = 6, height = 4, dpi = 300)
# PageValues distribution. Its possible outcome-related leakage is discussed
# in the report and investigated again in 02_models.R.
p2 <- ggplot(shoppers, aes(x = Revenue, y = PageValues, fill = Revenue)) +
geom_boxplot(show.legend = FALSE, outlier.alpha = 0.15) +
labs(title = "PageValues by purchase outcome",
x = "Session outcome", y = "PageValues") +
theme_minimal(base_size = 12)
ggsave("figures/pagevalues_box.png", p2, width = 6, height = 4, dpi = 300)
p3 <- ggplot(shoppers, aes(x = Month, fill = Revenue)) +
geom_bar(position = "fill") +
labs(title = "Purchase proportion by month",
x = "Month", y = "Proportion", fill = "Purchase") +
theme_minimal(base_size = 12)
ggsave("figures/month_rate.png", p3, width = 7, height = 4, dpi = 300)
# Numeric correlation plot.
numeric_data <- shoppers %>% select(where(is.numeric))
correlation <- cor(numeric_data, use = "pairwise.complete.obs")
png("figures/correlation.png", width = 1100, height = 1000, res = 140)
Page 2
par(mar = c(9, 9, 3, 2))
heatmap(correlation, symm = TRUE, margins = c(10, 10),
main = "Correlation between numeric predictors")
dev.off()
# Save compact descriptive summaries.
capture.output(summary(shoppers), file = "results/data_summary.txt")
cat("\nEDA complete. Figures are in /figures and audit files are in /results.\n")
# =====================================================================
# MODELLING SECTION
# =====================================================================
# ============================================================
# Unified modelling section
# Four-classifier comparison:
# GLM, LDA, Random Forest and a two-hidden-layer MLP.
# Also repeats the comparison without PageValues as a leakage
# sensitivity analysis.
# ============================================================
cran_packages <- c("tidyverse", "MASS", "ranger", "pROC", "PRROC")
missing <- cran_packages[
!vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing)) {
stop("Install missing packages: ", paste(missing, collapse = ", "),
". Run Install_packages.R first.")
}
if (!requireNamespace("keras3", quietly = TRUE)) {
stop("Package 'keras3' is required for the deep-learning model. ",
"Run Install_packages.R, then configure the TensorFlow backend ",
"using keras3::install_keras(backend = 'tensorflow').")
}
library(tidyverse)
library(MASS)
library(ranger)
library(pROC)
library(PRROC)
library(keras3)
set.seed(42)
keras3::set_random_seed(42)
data_path <- file.path("data", "online_shoppers_intention.csv")
if (!file.exists(data_path)) {
stop("Dataset not found. Open the RStudio project and check data/online_shoppers_intention.csv.")
}
dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
dir.create("models", showWarnings = FALSE)
raw <- read.csv(data_path, stringsAsFactors = FALSE)
# Predictor set used in the report: 13 predictors after excluding
# OperatingSystems, Browser, Region and TrafficType.
predictor_names <- c(
"Administrative", "Administrative_Duration",
"Informational", "Informational_Duration",
"ProductRelated", "ProductRelated_Duration",
"BounceRates", "ExitRates", "PageValues", "SpecialDay",
"Month", "VisitorType", "Weekend"
)
needed <- c(predictor_names, "Revenue")
if (!all(needed %in% names(raw))) {
stop("One or more expected dataset columns are missing.")
}
if (anyNA(raw[, needed])) {
stop("Missing values found in modelling columns. Add an explicit missing-data strategy.")
}
dat <- raw[, needed]
dat$Revenue <- factor(ifelse(dat$Revenue, "Yes", "No"), levels = c("No", "Yes"))
dat$Month <- factor(dat$Month)
dat$VisitorType <- factor(dat$VisitorType)
dat$Weekend <- factor(dat$Weekend)
# Stratified 70/15/15 split. The split is performed within each class.
stratified_split <- function(y, seed = 42) {
set.seed(seed)
train_idx <- integer(0)
valid_idx <- integer(0)
test_idx <- integer(0)
for (lev in levels(y)) {
idx <- which(y == lev)
Page 3
idx <- sample(idx)
n <- length(idx)
n_train <- floor(0.70 * n)
n_valid <- floor(0.15 * n)
train_idx <- c(train_idx, idx[seq_len(n_train)])
valid_idx <- c(valid_idx, idx[n_train + seq_len(n_valid)])
test_idx <- c(test_idx, idx[(n_train + n_valid + 1):n])
}
list(
train = sort(train_idx),
valid = sort(valid_idx),
test = sort(test_idx)
)
}
splits <- stratified_split(dat$Revenue, 42)
train <- dat[splits$train, , drop = FALSE]
valid <- dat[splits$valid, , drop = FALSE]
test <- dat[splits$test, , drop = FALSE]
cat("Split sizes:\n")
print(c(train = nrow(train), validation = nrow(valid), test = nrow(test)))
cat("\nClass proportions:\n")
print(rbind(
train = prop.table(table(train$Revenue)),
validation = prop.table(table(valid$Revenue)),
test = prop.table(table(test$Revenue))
))
# F1-optimal threshold chosen using validation predictions only.
choose_threshold <- function(y, prob) {
thresholds <- seq(0.05, 0.95, by = 0.01)
f1_values <- vapply(thresholds, function(t) {
pred <- ifelse(prob >= t, "Yes", "No")
tp <- sum(pred == "Yes" & y == "Yes")
fp <- sum(pred == "Yes" & y == "No")
fn <- sum(pred == "No" & y == "Yes")
precision <- if ((tp + fp) == 0) 0 else tp / (tp + fp)
recall <- if ((tp + fn) == 0) 0 else tp / (tp + fn)
if ((precision + recall) == 0) 0 else 2 * precision * recall / (precision + recall)
}, numeric(1))
thresholds[which.max(f1_values)]
}
calculate_metrics <- function(y, prob, threshold, model, feature_set) {
pred <- factor(ifelse(prob >= threshold, "Yes", "No"), levels = c("No", "Yes"))
tp <- sum(pred == "Yes" & y == "Yes")
tn <- sum(pred == "No" & y == "No")
fp <- sum(pred == "Yes" & y == "No")
fn <- sum(pred == "No" & y == "Yes")
precision <- if ((tp + fp) == 0) 0 else tp / (tp + fp)
recall <- if ((tp + fn) == 0) 0 else tp / (tp + fn)
specificity <- if ((tn + fp) == 0) 0 else tn / (tn + fp)
f1 <- if ((precision + recall) == 0) 0 else 2 * precision * recall / (precision + recall)
roc_auc <- as.numeric(pROC::auc(
pROC::roc(y, prob, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
))
pr_auc <- PRROC::pr.curve(
scores.class0 = prob[y == "Yes"],
scores.class1 = prob[y == "No"],
curve = FALSE
)$auc.integral
tibble(
feature_set = feature_set, model = model, threshold = threshold,
ROC_AUC = roc_auc, PR_AUC = pr_auc,
precision = precision, recall = recall, specificity = specificity,
F1 = f1, TP = tp, TN = tn, FP = fp, FN = fn
)
}
# Fit and predict one four-model comparison. For the primary analysis,
# PageValues is included; the sensitivity analysis removes it.
run_comparison <- function(include_pagevalues = TRUE, label = "with_PageValues") {
features <- predictor_names
if (!include_pagevalues) features <- setdiff(features, "PageValues")
train_df <- train[, c(features, "Revenue"), drop = FALSE]
valid_df <- valid[, c(features, "Revenue"), drop = FALSE]
test_df <- test[, c(features, "Revenue"), drop = FALSE]
# Class weighting: positive cases receive n_negative / n_positive weight.
class_ratio <- sum(train_df$Revenue == "No") / sum(train_df$Revenue == "Yes")
glm_weights <- ifelse(train_df$Revenue == "Yes", class_ratio, 1)
ranger_weights <- c(No = 1, Yes = class_ratio)
# 1. Logistic regression (binomial GLM).
glm_fit <- glm(
Page 4
Revenue ~ ., data = train_df, family = binomial(),
weights = glm_weights, control = glm.control(maxit = 100)
)
glm_valid <- predict(glm_fit, newdata = valid_df, type = "response")
glm_test <- predict(glm_fit, newdata = test_df, type = "response")
# 2. Linear discriminant analysis. Uses empirical class priors.
lda_fit <- MASS::lda(Revenue ~ ., data = train_df,
prior = prop.table(table(train_df$Revenue)))
lda_valid <- predict(lda_fit, newdata = valid_df)$posterior[, "Yes"]
lda_test <- predict(lda_fit, newdata = test_df)$posterior[, "Yes"]
# 3. Random forest. ranger returns class probabilities.
rf_fit <- ranger(
Revenue ~ ., data = train_df,
num.trees = 500,
mtry = max(1, floor(sqrt(length(features)))),
probability = TRUE,
class.weights = ranger_weights,
importance = "permutation",
seed = 42
)
rf_valid <- predict(rf_fit, data = valid_df)$predictions[, "Yes"]
rf_test <- predict(rf_fit, data = test_df)$predictions[, "Yes"]
# 4. Two-hidden-layer multilayer perceptron.
# model.matrix creates dummy variables for categorical predictors.
x_train <- model.matrix(~ . - 1, data = train_df[, features, drop = FALSE])
x_valid <- model.matrix(~ . - 1, data = valid_df[, features, drop = FALSE])
x_test <- model.matrix(~ . - 1, data = test_df[, features, drop = FALSE])
# Align columns in validation/test with training columns.
align_matrix <- function(x, target_names) {
missing_cols <- setdiff(target_names, colnames(x))
if (length(missing_cols)) {
zeros <- matrix(0, nrow(x), length(missing_cols),
dimnames = list(NULL, missing_cols))
x <- cbind(x, zeros)
}
x[, target_names, drop = FALSE]
}
x_valid <- align_matrix(x_valid, colnames(x_train))
x_test <- align_matrix(x_test, colnames(x_train))
numeric_columns <- intersect(
c("Administrative", "Administrative_Duration", "Informational",
"Informational_Duration", "ProductRelated", "ProductRelated_Duration",
"BounceRates", "ExitRates", "PageValues", "SpecialDay"),
colnames(x_train)
)
train_means <- colMeans(x_train[, numeric_columns, drop = FALSE])
train_sds <- apply(x_train[, numeric_columns, drop = FALSE], 2, sd)
train_sds[!is.finite(train_sds) | train_sds == 0] <- 1
x_train[, numeric_columns] <- sweep(
sweep(x_train[, numeric_columns, drop = FALSE], 2, train_means, "-"),
2, train_sds, "/"
)
x_valid[, numeric_columns] <- sweep(
sweep(x_valid[, numeric_columns, drop = FALSE], 2, train_means, "-"),
2, train_sds, "/"
)
x_test[, numeric_columns] <- sweep(
sweep(x_test[, numeric_columns, drop = FALSE], 2, train_means, "-"),
2, train_sds, "/"
)
y_train <- as.numeric(train_df$Revenue == "Yes")
y_valid <- as.numeric(valid_df$Revenue == "Yes")
y_test <- as.numeric(test_df$Revenue == "Yes")
mlp <- keras_model_sequential(input_shape = c(ncol(x_train))) |>
layer_dense(units = 32, activation = "relu") |>
layer_dropout(rate = 0.30) |>
layer_dense(units = 16, activation = "relu") |>
layer_dropout(rate = 0.30) |>
layer_dense(units = 1, activation = "sigmoid")
mlp |> compile(
optimizer = optimizer_adam(),
loss = "binary_crossentropy",
metrics = c("accuracy")
)
history <- mlp |> fit(
x = x_train, y = y_train,
validation_data = list(x_valid, y_valid),
epochs = 100,
batch_size = 128,
Page 5
class_weight = list("0" = 1, "1" = class_ratio),
callbacks = list(callback_early_stopping(
monitor = "val_loss", patience = 10, restore_best_weights = TRUE
)),
verbose = 1
)
mlp_valid <- as.numeric(predict(mlp, x_valid, verbose = 0))
mlp_test <- as.numeric(predict(mlp, x_test, verbose = 0))
valid_probs <- list(
"Logistic regression" = as.numeric(glm_valid),
"LDA" = as.numeric(lda_valid),
"Random forest" = as.numeric(rf_valid),
"MLP neural network" = as.numeric(mlp_valid)
)
test_probs <- list(
"Logistic regression" = as.numeric(glm_test),
"LDA" = as.numeric(lda_test),
"Random forest" = as.numeric(rf_test),
"MLP neural network" = as.numeric(mlp_test)
)
metrics <- list()
predictions <- list()
for (model_name in names(valid_probs)) {
threshold <- choose_threshold(valid_df$Revenue, valid_probs[[model_name]])
metrics[[model_name]] <- calculate_metrics(
test_df$Revenue, test_probs[[model_name]], threshold,
model_name, label
)
predictions[[model_name]] <- tibble(
actual = test_df$Revenue,
probability = test_probs[[model_name]],
predicted = factor(ifelse(test_probs[[model_name]] >= threshold,
"Yes", "No"), levels = c("No", "Yes")),
model = model_name,
feature_set = label
)
}
# Save fitted models and MLP training history for reproducibility.
saveRDS(
list(glm = glm_fit, lda = lda_fit, random_forest = rf_fit,
mlp = mlp, mlp_history = history,
feature_names = features, threshold_source = "validation set",
numeric_means = train_means, numeric_sds = train_sds),
file = file.path("models", paste0("fitted_models_", label, ".rds"))
)
# Save logistic odds ratios and random-forest importance.
odds <- tibble(
term = names(coef(glm_fit)),
coefficient = as.numeric(coef(glm_fit)),
odds_ratio = exp(as.numeric(coef(glm_fit)))
)
write.csv(odds, file.path("results", paste0("glm_odds_ratios_", label, ".csv")),
row.names = FALSE)
importance <- tibble(
predictor = names(rf_fit$variable.importance),
importance = as.numeric(rf_fit$variable.importance)
) %>% arrange(desc(importance))
write.csv(importance,
file.path("results", paste0("rf_variable_importance_", label, ".csv")),
row.names = FALSE)
list(
metrics = bind_rows(metrics),
predictions = bind_rows(predictions),
validation_predictions = valid_probs
)
}
cat("\nRunning primary comparison (with PageValues)...\n")
primary <- run_comparison(TRUE, "with_PageValues")
cat("\nRunning leakage sensitivity comparison (without PageValues)...\n")
sensitivity <- run_comparison(FALSE, "without_PageValues")
all_metrics <- bind_rows(primary$metrics, sensitivity$metrics)
all_predictions <- bind_rows(primary$predictions, sensitivity$predictions)
write.csv(all_metrics, "results/test_metrics.csv", row.names = FALSE)
write.csv(all_predictions, "results/test_predictions.csv", row.names = FALSE)
# Confusion matrices as a compact CSV.
confusions <- all_metrics %>%
select(feature_set, model, TP, TN, FP, FN)
Page 6
write.csv(confusions, "results/confusion_matrix_counts.csv", row.names = FALSE)
# ROC curves for all models and both feature sets.
roc_frames <- list()
for (i in seq_len(nrow(all_metrics))) {
row <- all_metrics[i, ]
pred <- all_predictions %>%
filter(feature_set == row$feature_set, model == row$model)
roc_obj <- pROC::roc(pred$actual, pred$probability,
levels = c("No", "Yes"), direction = "<", quiet = TRUE)
coords <- as.data.frame(pROC::coords(
roc_obj, x = "all", ret = c("specificity", "sensitivity"),
transpose = FALSE
))
roc_frames[[i]] <- tibble(
FPR = 1 - coords$specificity,
TPR = coords$sensitivity,
model = row$model,
feature_set = row$feature_set
)
}
roc_data <- bind_rows(roc_frames)
p_roc <- ggplot(roc_data, aes(FPR, TPR, colour = model)) +
geom_line(linewidth = 0.8) +
geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
facet_wrap(~ feature_set) +
coord_equal() +
labs(title = "ROC curves on the held-out test set",
x = "False positive rate", y = "True positive rate", colour = "Model") +
theme_minimal(base_size = 11)
ggsave("figures/roc_curves.png", p_roc, width = 9, height = 5.5, dpi = 300)
# Precision-recall curves.
pr_frames <- list()
for (i in seq_len(nrow(all_metrics))) {
row <- all_metrics[i, ]
pred <- all_predictions %>%
filter(feature_set == row$feature_set, model == row$model)
pr <- PRROC::pr.curve(
scores.class0 = pred$probability[pred$actual == "Yes"],
scores.class1 = pred$probability[pred$actual == "No"],
curve = TRUE
)
curve <- as.data.frame(pr$curve)
names(curve)[1:3] <- c("Recall", "Precision", "Threshold")
pr_frames[[i]] <- tibble(
Recall = curve$Recall,
Precision = curve$Precision,
model = row$model,
feature_set = row$feature_set
)
}
pr_data <- bind_rows(pr_frames)
p_pr <- ggplot(pr_data, aes(Recall, Precision, colour = model)) +
geom_line(linewidth = 0.8) +
facet_wrap(~ feature_set) +
labs(title = "Precision-recall curves on the held-out test set",
x = "Recall", y = "Precision", colour = "Model") +
theme_minimal(base_size = 11)
ggsave("figures/pr_curves.png", p_pr, width = 9, height = 5.5, dpi = 300)
# Plot the main comparison metrics.
metric_long <- all_metrics %>%
select(feature_set, model, ROC_AUC, PR_AUC, F1) %>%
pivot_longer(cols = c(ROC_AUC, PR_AUC, F1),
names_to = "metric", values_to = "value")
p_metrics <- ggplot(metric_long, aes(model, value, fill = model)) +
geom_col(show.legend = FALSE) +
facet_grid(metric ~ feature_set) +
coord_cartesian(ylim = c(0, 1)) +
labs(title = "Held-out test performance",
x = NULL, y = "Score") +
theme_minimal(base_size = 10) +
theme(axis.text.x = element_text(angle = 25, hjust = 1))
ggsave("figures/model_comparison.png", p_metrics,
width = 10, height = 7, dpi = 300)
cat("\nMODEL COMPARISON COMPLETE\n")
print(all_metrics %>% arrange(feature_set, desc(PR_AUC)))
cat("\nFiles saved to results/, figures/ and models/.\n")
cat("Important: thresholds were selected on validation data; final metrics use the test data.\n")
