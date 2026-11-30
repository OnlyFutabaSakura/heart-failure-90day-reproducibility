# Fit administratively censored Cox models and compute fold-specific 90-day risks.
library(survival)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3)
cohort <- read.csv(args[[1]])
fold_plan <- read.csv(args[[2]])
output_dir <- args[[3]]
horizon <- 90
cohort$time90 <- pmin(cohort$time, horizon)
cohort$event90 <- as.integer(cohort$DEATH_EVENT == 1 & cohort$time <= horizon)
stopifnot(sum(cohort$event90) == 69, all(cohort$time90 > 0))

features <- list(
  A = c("age", "ejection_fraction"),
  B = c("age", "ejection_fraction", "serum_sodium", "serum_creatinine")
)

fit_model <- function(train, predictors, time_interaction) {
  terms <- predictors
  if (time_interaction) terms <- c(terms, "tt(ejection_fraction)")
  formula <- reformulate(terms, response = "Surv(time90, event90)")
  if (time_interaction) {
    coxph(formula, data = train, ties = "efron",
          tt = function(x, t, ...) (x / 10) * log(t / horizon))
  } else {
    coxph(formula, data = train, ties = "efron", x = TRUE)
  }
}

predict_risk <- function(model, train, new_data, predictors, time_interaction) {
  event_times <- sort(unique(train$time90[train$event90 == 1]))
  n_events <- tabulate(match(train$time90[train$event90 == 1], event_times), nbins = length(event_times))
  beta <- coef(model)
  hazard_multipliers <- function(data) {
    level <- drop(as.matrix(data[, predictors, drop = FALSE]) %*% beta[predictors])
    slope <- if (time_interaction) beta[["tt(ejection_fraction)"]] * data$ejection_fraction / 10 else rep(0, nrow(data))
    exp(level + outer(slope, log(event_times / horizon)))
  }
  # Efron coefficient estimates and Breslow baseline increments, matching the
  # original pipeline. Evaluate the interaction at each training event time.
  denominators <- colSums(hazard_multipliers(train) * outer(train$time90, event_times, ">="))
  increments <- n_events / denominators
  risk <- -expm1(-drop(hazard_multipliers(new_data) %*% increments))
  stopifnot(all(is.finite(risk)), all(risk >= 0), all(risk <= 1))
  risk
}

ph_rows <- list()
comparison <- list()
for (name in names(features)) {
  predictors <- features[[name]]
  proportional <- fit_model(cohort, predictors, FALSE)
  interaction <- fit_model(cohort, predictors, TRUE)
  ph <- as.data.frame(cox.zph(proportional, transform = "km", global = TRUE)$table)
  ph_rows[[name]] <- data.frame(model = name, term = rownames(ph), ph, row.names = NULL)
  lr <- 2 * (interaction$loglik[2] - proportional$loglik[2])
  log_hr_per_10 <- function(day) {
    10 * coef(interaction)[["ejection_fraction"]] + coef(interaction)[["tt(ejection_fraction)"]] * log(day / horizon)
  }
  comparison[[name]] <- data.frame(
    model = name, lr_chisq = lr, df = 1, p = pchisq(lr, 1, lower.tail = FALSE),
    interaction_coef = coef(interaction)[["tt(ejection_fraction)"]],
    ef_hr_per_10_at_day_30 = exp(log_hr_per_10(30)), ef_hr_per_10_at_day_90 = exp(log_hr_per_10(90))
  )
}
write.csv(do.call(rbind, ph_rows), file.path(output_dir, "heart_failure_cox_90day_ph.csv"), row.names = FALSE)
write.csv(do.call(rbind, comparison), file.path(output_dir, "heart_failure_cox_90day_interaction.csv"), row.names = FALSE)

predictions <- lapply(split(fold_plan, list(fold_plan$seed, fold_plan$fold)), function(held_out) {
  validation <- cohort[match(held_out$uci_record, cohort$uci_record), ]
  train <- cohort[!(cohort$uci_record %in% validation$uci_record), ]
  stopifnot(nrow(train) + nrow(validation) == nrow(cohort))
  for (name in names(features)) {
    predictors <- features[[name]]
    for (time_interaction in c(FALSE, TRUE)) {
      model <- fit_model(train, predictors, time_interaction)
      kind <- if (time_interaction) "interaction" else "ph"
      column <- paste("risk", kind, tolower(name), sep = "_")
      held_out[[column]] <- predict_risk(model, train, validation, predictors, time_interaction)
    }
  }
  held_out
})
write.csv(do.call(rbind, predictions), file.path(output_dir, "predictions.csv"), row.names = FALSE)
