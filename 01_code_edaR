##### SECTION 1: LOAD DATA #####
library(tidyverse)
set.seed(42)
dir.create("figures", showWarnings = FALSE)

shoppers <- read.csv("data/online_shoppers_intention.csv",
                     stringsAsFactors = FALSE)

##### SECTION 2: DATA QUALITY CHECKS #####
dim(shoppers)                       # expect 12330 x 18
str(shoppers)
head(shoppers)
colSums(is.na(shoppers))
cat("Duplicated rows:", sum(duplicated(shoppers)), "\n")
summary(shoppers)

for (v in c("Month", "VisitorType", "Weekend", "Revenue")) {
  cat("\n", v, ":\n", sep = "")
  print(table(shoppers[[v]], useNA = "ifany"))
}

shoppers <- shoppers %>%
  mutate(Month = factor(Month),
         VisitorType = factor(VisitorType),
         Weekend = factor(Weekend),
         Revenue = factor(Revenue, levels = c(FALSE, TRUE),
                          labels = c("No", "Yes")))

##### SECTION 3: EDA #####
print(table(shoppers$Revenue))
print(round(prop.table(table(shoppers$Revenue)), 3))

ggplot(shoppers, aes(Revenue, fill = Revenue)) +
  geom_bar(show.legend = FALSE) +
  labs(title = "Purchase vs no purchase")
ggsave("figures/response_bar.png", width = 6, height = 4)

ggplot(shoppers, aes(Revenue, PageValues)) + geom_boxplot() +
  labs(title = "Page values by purchase")
ggsave("figures/pagevalues_box.png", width = 6, height = 4)

ggplot(shoppers, aes(Month, fill = Revenue)) +
  geom_bar(position = "fill") +
  labs(y = "Proportion", title = "Purchase rate by month")
ggsave("figures/month_rate.png", width = 7, height = 4)

num <- shoppers %>% select(where(is.numeric))
png("figures/correlation.png", width = 900, height = 900)
heatmap(cor(num), symm = TRUE, margins = c(12, 12))
dev.off()
