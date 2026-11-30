# Run with Rscript heart_failure_cox_ph.R /path/to/uci-download.zip [output_dir]
library(survival)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% 1:2)
output_dir <- if (length(args) == 2) args[[2]] else "."
data <- read.csv(unz(args[[1]], "heart_failure_clinical_records_dataset.csv"))

models <- list(
  A = Surv(time, DEATH_EVENT) ~ age + ejection_fraction,
  B = Surv(time, DEATH_EVENT) ~ age + ejection_fraction + serum_sodium + serum_creatinine
)

results <- lapply(names(models), function(name) {
  model <- coxph(models[[name]], data = data, ties = "efron", x = TRUE)
  ph <- cox.zph(model, transform = "km", global = TRUE)
  tab <- as.data.frame(ph$table)
  message(paste(name, "n =", model$n, "events =", model$nevent, "partial log-likelihood =", model$loglik[2]))
  data.frame(model = name, term = rownames(tab), tab, row.names = NULL)
})
results <- do.call(rbind, results)
write.csv(results, file.path(output_dir, "heart_failure_cox_ph.csv"), row.names = FALSE)
print(results, digits = 7, row.names = FALSE)
