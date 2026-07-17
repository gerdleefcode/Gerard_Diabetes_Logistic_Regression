# Simple logistic regression pipeline for diabetes risk prediction
# Save as e.g. diabetes_logistic_method.R and run in R/RStudio
# Author: (auto-generated). Adjust thresholds/output paths as needed.

# --- 1) Packages (install if needed) ---
packages <- c("dplyr", "ggplot2", "pROC")
new.packages <- packages[!(packages %in% installed.packages()[, "Package"])]
if(length(new.packages)) install.packages(new.packages, dependencies = TRUE)
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(pROC)
})

# --- 2) Where to save outputs (auto-detect Desktop) ---
output_dir <- if (.Platform$OS.type == "windows") {
  file.path(Sys.getenv("USERPROFILE"), "Desktop")
} else {
  file.path(Sys.getenv("HOME"), "Desktop")
}
message("Outputs will be saved to: ", output_dir)

# --- 3) Read data (looks on Desktop first, then working directory) ---
possible_paths <- c(file.path(output_dir, "synthetic_diabetes_data.csv"), "synthetic_diabetes_data.csv")
data_path <- possible_paths[which(file.exists(possible_paths))[1]]
if(is.na(data_path)) stop("Cannot find 'synthetic_diabetes_data.csv'. Put it on your Desktop or current working directory.")
data <- read.csv(data_path, stringsAsFactors = FALSE)

# --- 4) Minimal data preprocessing ---
# Ensure categorical predictors are factors and set sensible reference levels
data$sex <- factor(data$sex)                                      # "Female"/"Male"
data$physical_activity <- factor(data$physical_activity,
                                 levels = c("Low", "Moderate", "High"))
data$smoking_status <- factor(data$smoking_status,
                              levels = c("Never", "Former", "Current"))
data$family_history <- factor(data$family_history, levels = c(0,1), labels = c("No","Yes"))

# Ensure numeric outcome (0/1)
data$diabetes5yr <- as.numeric(data$diabetes5yr)

# Relevel to set convenient references
if("Male" %in% levels(data$sex)) data$sex <- relevel(data$sex, ref = "Male")
data$physical_activity <- relevel(data$physical_activity, ref = "Low")
data$smoking_status <- relevel(data$smoking_status, ref = "Never")
data$family_history <- relevel(data$family_history, ref = "No")

# --- 5) Fit logistic regression ---
# Simple model using common predictors
formula <- diabetes5yr ~ age + sex + bmi + waist + sbp + fasting_glucose +
  physical_activity + smoking_status + family_history
model <- glm(formula, family = binomial(link = "logit"), data = data)

# Save textual model summary
sink(file.path(output_dir, "logistic_model_summary.txt"))
cat("Logistic regression summary\n\n")
print(summary(model))
sink()

# --- 6) Odds ratios (Wald) with 95% CI and p-values ---
coef_summary <- coef(summary(model))
OR <- exp(coef(model))
CI_wald <- exp(confint.default(model))   # fast approximate CIs
pvals <- coef_summary[, "Pr(>|z|)"]
or_table <- data.frame(
  term = names(OR),
  OR = OR,
  CI_lower = CI_wald[,1],
  CI_upper = CI_wald[,2],
  p_value = pvals,
  row.names = NULL,
  stringsAsFactors = FALSE
)
write.csv(or_table, file.path(output_dir, "odds_ratios_wald.csv"), row.names = FALSE)

# Print a short summary to console
cat("A few top outputs printed below:\n")
print(head(or_table, 10))

# --- 7) Predictions, risk stratification, save predictions ---
data$pred_prob <- predict(model, type = "response")

# Simple risk groups (adjust thresholds as you like)
# Low < 0.20 ; Medium 0.20-0.50 ; High >= 0.50
data$risk_group <- cut(data$pred_prob,
                       breaks = c(-Inf, 0.20, 0.50, Inf),
                       labels = c("Low", "Medium", "High"),
                       right = FALSE)
# Save predictions (including predicted prob and risk group)
write.csv(data, file.path(output_dir, "predictions_with_risk.csv"), row.names = FALSE)

# Save top high-risk patients
top20 <- data %>% arrange(desc(pred_prob)) %>% head(20)
write.csv(top20, file.path(output_dir, "top20_high_risk.csv"), row.names = FALSE)

# --- 8) Confusion matrix and simple performance metrics at cutoff 0.5 ---
cutoff <- 0.5
data$pred_class <- ifelse(data$pred_prob >= cutoff, 1, 0)
cm_table <- table(Predicted = data$pred_class, Actual = data$diabetes5yr)

TP <- sum(data$pred_class == 1 & data$diabetes5yr == 1)
TN <- sum(data$pred_class == 0 & data$diabetes5yr == 0)
FP <- sum(data$pred_class == 1 & data$diabetes5yr == 0)
FN <- sum(data$pred_class == 0 & data$diabetes5yr == 1)

accuracy <- (TP + TN) / nrow(data)
sensitivity <- ifelse((TP + FN) == 0, NA, TP / (TP + FN))
specificity <- ifelse((TN + FP) == 0, NA, TN / (TN + FP))
precision <- ifelse((TP + FP) == 0, NA, TP / (TP + FP))
npv <- ifelse((TN + FN) == 0, NA, TN / (TN + FN))

metrics <- data.frame(
  metric = c("cutoff","accuracy","sensitivity","specificity","precision","npv"),
  value = c(cutoff, accuracy, sensitivity, specificity, precision, npv),
  stringsAsFactors = FALSE
)
write.csv(as.data.frame(cm_table), file.path(output_dir, "confusion_matrix.csv"))
write.csv(metrics, file.path(output_dir, "performance_metrics.csv"), row.names = FALSE)

cat("Confusion matrix (cutoff = ", cutoff, "):\n")
print(cm_table)
print(metrics)

# --- 9) ROC curve and AUC (plot saved) ---
roc_obj <- roc(data$diabetes5yr, data$pred_prob, quiet = TRUE)
auc_val <- as.numeric(auc(roc_obj))
roc_plot <- ggroc(roc_obj) +
  ggtitle(sprintf("ROC curve (AUC = %.3f)", auc_val)) +
  theme_minimal() +
  annotate("text", x = 0.6, y = 0.15, label = paste0("AUC = ", round(auc_val, 3)), hjust = 0)
ggsave(filename = file.path(output_dir, "roc_curve.png"), plot = roc_plot, width = 6, height = 5)

# --- 10) Calibration (deciles) plot (observed vs predicted by decile) ---
calib <- data %>%
  mutate(decile = ntile(pred_prob, 10)) %>%
  group_by(decile) %>%
  summarise(mean_pred = mean(pred_prob), obs = mean(diabetes5yr), n = n()) %>%
  ungroup()
calib_plot <- ggplot(calib, aes(x = mean_pred, y = obs)) +
  geom_point(size = 3) + geom_line() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray") +
  labs(title = "Calibration plot (by deciles)",
       x = "Mean predicted probability",
       y = "Observed proportion") +
  theme_minimal()
ggsave(filename = file.path(output_dir, "calibration_plot.png"), plot = calib_plot, width = 6, height = 5)
write.csv(calib, file.path(output_dir, "calibration_by_decile.csv"), row.names = FALSE)

# --- 11) Odds-ratio plot (forest style) ---
coef_plot_df <- or_table %>% filter(term != "(Intercept)")
# Clean term names for display if desired
coef_plot_df$term <- factor(coef_plot_df$term, levels = rev(coef_plot_df$term))
or_plot <- ggplot(coef_plot_df, aes(x = term, y = OR)) +
  geom_point() +
  geom_errorbar(aes(ymin = CI_lower, ymax = CI_upper), width = 0.2) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray") +
  coord_flip() +
  labs(title = "Odds Ratios with 95% CI", x = "", y = "Odds Ratio") +
  theme_minimal()
ggsave(filename = file.path(output_dir, "odds_ratio_plot.png"), plot = or_plot, width = 7, height = 6)

# --- 12) Save fitted model object (optional) ---
saveRDS(model, file = file.path(output_dir, "logistic_model.rds"))

# --- Finished summary printed to console ---
cat("\nDone. Files saved to:\n")
print(list.files(output_dir, pattern = "logistic|roc|odds|predictions|confusion|performance|calibration|top20", full.names = TRUE))
cat("\nYou can change risk thresholds, predictors, or cutoff in the script (see variables `formula`, `cutoff`, and risk group breaks).\n")