library(tidyverse); library(MASS); library(ranger); library(pROC)
library(PRROC); library(caret); library(keras3)
source("01_eda.R")
set.seed(42)

# Predictors (anonymised code variables dropped: many sparse levels)
preds <- setdiff(names(shoppers),
  c("Revenue", "OperatingSystems", "Browser", "Region", "TrafficType"))
fml <- as.formula(paste("Revenue ~", paste(preds, collapse = " + ")))

# Stratified 70/15/15 split
idx <- createDataPartition(shoppers$Revenue, p = 0.7, list = FALSE)
train <- shoppers[idx, ]; rest <- shoppers[-idx, ]
idx2 <- createDataPartition(rest$Revenue, p = 0.5, list = FALSE)
val <- rest[idx2, ]; test <- rest[-idx2, ]

w <- sum(train$Revenue == "No") / sum(train$Revenue == "Yes")

# 1. Logistic regression (GLM, class-weighted)
glm_fit <- suppressWarnings(glm(fml, data = train, family = binomial,
  weights = ifelse(train$Revenue == "Yes", w, 1)))
p_glm <- function(d) predict(glm_fit, d, type = "response")

# 2. LDA
lda_fit <- lda(fml, data = train)
p_lda <- function(d) predict(lda_fit, d)$posterior[, "Yes"]

# 3. Random forest
rf_fit <- ranger(fml, data = train, probability = TRUE, num.trees = 500,
  class.weights = c(1, w), importance = "impurity", seed = 42)
p_rf <- function(d) predict(rf_fit, d)$predictions[, "Yes"]

# 4. MLP
mm <- function(d) model.matrix(fml, d)[, -1]
x_tr <- mm(train)
ctr <- colMeans(x_tr); sc <- apply(x_tr, 2, sd); sc[sc == 0] <- 1
sx <- function(d) scale(mm(d), ctr, sc)
y01 <- function(d) as.numeric(d$Revenue == "Yes")

set_random_seed(42)
mlp <- keras_model_sequential(input_shape = ncol(x_tr)) |>
  layer_dense(32, activation = "relu") |> layer_dropout(0.3) |>
  layer_dense(16, activation = "relu") |> layer_dropout(0.3) |>
  layer_dense(1, activation = "sigmoid")
mlp |> compile(optimizer = "adam", loss = "binary_crossentropy")
hist <- mlp |> fit(sx(train), y01(train), epochs = 100, batch_size = 128,
  validation_data = list(sx(val), y01(val)),
  class_weight = list("0" = 1, "1" = w),
  callbacks = list(callback_early_stopping(patience = 10,
                   restore_best_weights = TRUE)), verbose = 0)
p_mlp <- function(d) as.numeric(predict(mlp, sx(d), verbose = 0))

png("figures/mlp_training.png", width = 700, height = 450)
plot(hist); dev.off()

# Evaluation
models <- list("Logistic regression" = p_glm, "LDA" = p_lda,
               "Random forest" = p_rf, "MLP" = p_mlp)

best_thr <- function(p, y) {
  th <- seq(0.05, 0.95, 0.01)
  f1 <- sapply(th, function(t) {
    pr <- factor(ifelse(p >= t, "Yes", "No"), levels = c("No", "Yes"))
    F_meas(pr, y, relevant = "Yes")
  })
  th[which.max(f1)]
}

y <- test$Revenue
rows <- list(); rocs <- list(); prs <- list(); cms <- list()
for (nm in names(models)) {
  pf <- models[[nm]]
  thr <- best_thr(pf(val), val$Revenue)       # tuned on validation only
  p <- pf(test)
  pred <- factor(ifelse(p >= thr, "Yes", "No"), levels = c("No", "Yes"))
  cm <- confusionMatrix(pred, y, positive = "Yes", mode = "prec_recall")
  r <- roc(y, p, levels = c("No", "Yes"), quiet = TRUE)
  pr <- pr.curve(p[y == "Yes"], p[y == "No"], curve = TRUE)
  rocs[[nm]] <- r; prs[[nm]] <- pr; cms[[nm]] <- cm$table
  rows[[nm]] <- tibble(Model = nm, Threshold = thr,
    ROC_AUC = as.numeric(auc(r)), PR_AUC = pr$auc.integral,
    Precision = unname(cm$byClass["Precision"]),
    Recall = unname(cm$byClass["Recall"]), F1 = unname(cm$byClass["F1"]))
}
results <- bind_rows(rows)
print(results)
write.csv(results, "results_table.csv", row.names = FALSE)

# Confusion matrices
sink("confusion_matrices.txt"); print(cms); sink()
print(cms)

# ROC and PR curves
cols <- c("black", "blue", "darkgreen", "red")
png("figures/roc_curves.png", width = 700, height = 600)
plot(rocs[[1]], col = cols[1], main = "ROC curves (test set)")
for (i in 2:4) plot(rocs[[i]], col = cols[i], add = TRUE)
legend("bottomright", names(models), col = cols, lwd = 2); dev.off()

png("figures/pr_curves.png", width = 700, height = 600)
plot(NA, xlim = c(0, 1), ylim = c(0, 1), xlab = "Recall",
     ylab = "Precision", main = "Precision-recall curves (test set)")
for (i in 1:4) lines(prs[[i]]$curve[, 1], prs[[i]]$curve[, 2], col = cols[i])
abline(h = mean(y == "Yes"), lty = 2)
legend("topright", names(models), col = cols, lwd = 2); dev.off()

# Odds ratios (GLM) and random forest importance
or <- exp(cbind(OR = coef(glm_fit), confint.default(glm_fit)))
print(round(or, 3))
write.csv(round(or, 3), "glm_odds_ratios.csv")
imp <- sort(rf_fit$variable.importance, decreasing = TRUE)
print(round(imp, 2))
write.csv(data.frame(Variable = names(imp), Importance = imp),
          "rf_importance.csv", row.names = FALSE)

sessionInfo()
