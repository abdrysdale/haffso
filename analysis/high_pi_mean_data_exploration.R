# An analysis script exploring high resistivity and high pressure mean index
# 14/02/2023
# by Alex Drysdale
library(ggplot2)
library(fitdistrplus)
library(leaps)
library(tidyverse)
library(glmnet)
library(pscl)
library(glue)

rm(list = ls())

# Key
# PI -> Pressure Index (P_max - P_min) / P_mean
# RI -> Resistive Index (Q_max - Q_min) / Q_max

carotid.idx <- 4
femoral.idx <- 72

PI.data <- read.csv('../data/adan56_pi_mean.csv')
ri.data <- read.csv('../data/adan56_ri.csv')
patient.data <- read.csv('../data/adan56_patient_data.csv')

###### Rejected: A high PI in the carotid artery does not correlate to a high average (over all vessels) PI.######
# p < 0.001

PI <- data.frame(carotid = PI.data$Pressure.Index[PI.data$Vessel.Index == carotid.idx])
PI$femoral <- PI.data$Pressure.Index[PI.data$Vessel.Index == femoral.idx]
PI$average <- apply(matrix(PI.data$Pressure.Index, nrow=dim(patient.data)[1], byrow=T), 1, mean)

m.carotid <- lm(average ~ carotid, data=PI)
m0 <- lm(average ~ 1, data=PI)
summary(m.carotid)
anova(m0, m.carotid)
AIC(m0, m.carotid)

m.femoral <- lm(average ~ femoral, data=PI)
summary(m.femoral)
anova(m0, m.femoral)
AIC(m0, m.femoral)

pred <- data.frame(carotid = seq(min(PI$carotid), max(PI$carotid), 0.01))
pred$femoral <- seq(min(PI$femoral), max(PI$femoral), length.out=dim(pred)[1])
pred$average.carotid <- predict(m.carotid, newdata=pred)
pred$average.femoral <- predict(m.femoral, newdata=pred)

ggplot(PI, aes(x=carotid, y=average)) + 
  geom_point(aes(x=femoral, y=average, col='Femoral')) +
  geom_point(aes(col='Carotid')) +
  geom_line(data=pred, aes(x=carotid, y=average.carotid, col='Carotid')) +
  geom_line(data=pred, aes(x=femoral, y=average.femoral, col='Femoral')) +
  labs(col='Vessel', x='Vessel Pressure Index', y='Average Pressure Index')
# Thus Carotid artery PI is a good predictor for vessel average PI

###### Rejected: A high PI in the carotid artery does not correlate to a femoral PI. ######
# p < 0.001

m <- lm(femoral ~ carotid, data=PI)
m0 <- lm(femoral ~ 1, data=PI)
summary(m)
anova(m0, m)
AIC(m0, m)

pred$femoral <- predict(m, newdata=pred)

ggplot(PI, aes(x=carotid, y=femoral)) + 
  geom_point(aes(col='Data')) +
  geom_line(data=pred, aes(x=carotid, y=femoral, col='Fit')) + 
  labs(col='', x='Carotid Pressure Index', y='Femoral Pressure Index')
# Thus Carotid artery PI is a good predictor for femoral PI


###### Rejected: PI in the carotid artery does not correlate to a carotid RI. #####
# p < 0.001
metric <- data.frame(carotid.PI = PI$carotid)
metric$carotid.ri <- ri.data$Resistivity.Index[ri.data$Vessel.Index == carotid.idx]

# Linear
m <- lm(carotid.ri ~ carotid.PI, data=metric)
m0 <- lm(carotid.ri ~ 1, data=metric)
summary(m)
anova(m0, m)
AIC(m0, m)

# Quadratic
metric$carotid.PI2 <- metric$carotid.PI^2
m.sq <- lm(carotid.ri ~ carotid.PI + carotid.PI2, data=metric)
summary(m.sq)
anova(m, m.sq)
AIC(m, m.sq)
# A slight improvement

# Logarithmic
metric$carotid.PI.log <- log(metric$carotid.PI)
m.log <- lm(carotid.ri ~ carotid.PI + carotid.PI.log, data=metric)
summary(m.log)
anova(m, m.log)
AIC(m.sq, m.log)
# A slight improvement

pred <- data.frame(carotid.PI = seq(min(metric$carotid.PI), max(metric$carotid.PI), 0.01))
pred$carotid.PI2 <- pred$carotid.PI^2
pred$carotid.PI.log <- log(pred$carotid.PI)

pred$carotid.ri <- predict(m, newdata=pred)
pred$carotid.ri.sq <- predict(m.sq, newdata=pred)
pred$carotid.ri.log <- predict(m.log, newdata=pred)

ggplot(metric, aes(x=carotid.PI, y=carotid.ri)) + 
  geom_point(aes(col='Data')) +
  geom_line(data=pred, aes(x=carotid.PI, y=carotid.ri, col='Linear Prediction')) +
  geom_line(data=pred, aes(x=carotid.PI, y=carotid.ri.sq, col='Quadratic Prediction')) +
  geom_line(data=pred, aes(x=carotid.PI, y=carotid.ri.log, col='Logarithmic Prediction')) +
  labs(col='', x='Carotid Pressure Index', y='Carotid Resistivity Index')

##### Rejected: RI in the carotid artery does not correlate to average vessel RI ####
# p < 0.001

ri <- data.frame(carotid = ri.data$Resistivity.Index[ri.data$Vessel.Index == carotid.idx])
ri$femoral <- ri.data$Resistivity.Index[ri.data$Vessel.Index == femoral.idx]
ri$average <- apply(matrix(ri.data$Resistivity.Index, nrow=dim(patient.data)[1], byrow=T), 1, mean)

m.carotid <- lm(average ~ carotid, data=ri)
m0 <- lm(average ~ 1, data=ri)
summary(m.carotid)
anova(m0, m.carotid)
AIC(m0, m.carotid)
# Thus Carotid artery RI is a good predictor for vessel average RI

m.femoral <- lm(average ~ femoral, data=ri)
m0 <- lm(average ~ 1, data=ri)
summary(m.femoral)
anova(m0, m.femoral)
AIC(m0, m.femoral)
# Thus Femoral artery RI is a good predictor for vessel average RI

pred <- data.frame(carotid = seq(min(ri.data$Resistivity.Index), max(ri.data$Resistivity.Index), 0.01))
pred$femoral <- pred$carotid
pred$average.carotid <- predict(m.carotid, newdata=pred)
pred$average.femoral <- predict(m.femoral, newdata=pred)

ggplot(ri, aes(x=carotid, y=average)) + 
  geom_point(aes(col='Carotid')) +
  geom_point(aes(x=femoral, y=average, col='Femoral')) +
  geom_line(data=pred, aes(x=carotid, y=average.carotid, col='Carotid')) +
  geom_line(data=pred, aes(x=femoral, y=average.femoral, col='Femoral')) +
  labs(col='Artery', x='Vessel Resistivity Index', y='Average Resistivity Index')
# Visually, it looks as if a higher carotid (and femoral) RI does correlate to a higher average resistive index.
# The femoral artery resistivity index is a better predictor for average resistivity index.

##### Rejected: An abnormal carotid PI does not correlate to an abnormal carotid RI ####

carotid <- data.frame(PI = metric$carotid.PI)
carotid$ri <- metric$carotid.ri
carotid$p_idx <- seq(length(carotid$PI))

sort.PI.idx <- sort(carotid$PI, index.return=T)$ix
carotid$PI.sort.norm <- carotid$PI[sort.PI.idx] / max(carotid$PI)
carotid$ri.sort.norm <- carotid$ri[sort.PI.idx] / max(carotid$ri)

ggplot(data=carotid, aes(x=p_idx, y=PI.sort.norm)) + 
  geom_point(aes(col='Pressure Index')) + 
  geom_point(aes(y=ri.sort.norm, col='Resistivity Index')) +
  labs(x='Sorted Patient Index', y='Relative Index', col='Relative Index\n(index / max(index))')
# First glance says that there's no obvious abnormal RI compared to PI.

# Defining an abnormal PI
par(mfrow=c(2,3))
hist(carotid$PI)
qqnorm(carotid$PI)
qqline(carotid$PI)
descdist(carotid$PI)
hist(log(carotid$PI))
qqnorm(log(carotid$PI))
qqline(log(carotid$PI))
descdist(log(carotid$PI))

carotid$PI.mean <- mean(carotid$PI)
carotid$PI.up.68 <- exp(log(carotid$PI.mean) + sd(log(carotid$PI)))
carotid$PI.low.68 <- exp(log(carotid$PI.mean) - sd(log(carotid$PI)))
carotid$PI.up.95 <- exp(log(carotid$PI.mean) + 2 * sd(log(carotid$PI)))
carotid$PI.low.95 <- exp(log(carotid$PI.mean) - 2 * sd(log(carotid$PI)))
carotid$PI.up.99 <- exp(log(carotid$PI.mean) + 3 * sd(log(carotid$PI)))
carotid$PI.low.99 <- exp(log(carotid$PI.mean) - 3 * sd(log(carotid$PI)))
carotid$PI.sort <- carotid$PI[sort.PI.idx]

ggplot(data=carotid, aes(x=p_idx, y=PI.sort)) +
  geom_point(aes(col='Data')) +
  geom_hline(aes(yintercept=PI.mean, col='Mean PI')) + 
  geom_hline(lty=2, aes(yintercept=PI.up.68, col='68%')) + 
  geom_hline(lty=2, aes(yintercept=PI.low.68, col='68%')) + 
  geom_hline(lty=2, aes(yintercept=PI.up.95, col='95%')) + 
  geom_hline(lty=2, aes(yintercept=PI.low.95, col='95%')) + 
  geom_hline(lty=2, aes(yintercept=PI.up.99, col='99%')) +
  geom_hline(lty=2, aes(yintercept=PI.low.99, col='99%')) + 
  labs(x='Sorted Patient Index', y='Pressure Index', col='')

# From this we'll define an abnormal PI as anything above the 95% confidence interval
carotid$PI.abnormal <- numeric(length(carotid$PI))
carotid$PI.abnormal[carotid$PI.sort < carotid$PI.up.95] = 0
carotid$PI.abnormal[carotid$PI.sort >= carotid$PI.up.95] = 1

# Finding how to classify an abnormal resistivity index
par(mfrow=c(1,3))
hist(carotid$ri)
qqnorm(carotid$ri)
qqline(carotid$ri)
descdist(carotid$ri)

carotid$ri.mean <- mean(carotid$ri)
carotid$ri.up.68 <- carotid$ri.mean + sd(carotid$ri)
carotid$ri.low.68 <- carotid$ri.mean - sd(carotid$ri)
carotid$ri.up.95 <- carotid$ri.mean + 2 * sd(carotid$ri)
carotid$ri.low.95 <- carotid$ri.mean - 2 * sd(carotid$ri)
carotid$ri.up.99 <- carotid$ri.mean + 3 * sd(carotid$ri)
carotid$ri.low.99 <- carotid$ri.mean - 3 * sd(carotid$ri)
sort.ri.idx <- sort(carotid$ri, index.return=T, decreasing=T)$ix
carotid$ri.sort <- carotid$ri[sort.ri.idx]

ggplot(data=carotid, aes(x=p_idx, y=ri.sort)) +
  geom_point(aes(col='Data')) +
  geom_hline(aes(yintercept=ri.mean, col='Mean RI')) + 
  geom_hline(lty=2, aes(yintercept=ri.up.68, col='68%')) + 
  geom_hline(lty=2, aes(yintercept=ri.low.68, col='68%')) + 
  geom_hline(lty=2, aes(yintercept=ri.up.95, col='95%')) + 
  geom_hline(lty=2, aes(yintercept=ri.low.95, col='95%')) + 
  geom_hline(lty=2, aes(yintercept=ri.up.99, col='99%')) +
  geom_hline(lty=2, aes(yintercept=ri.low.99, col='99%')) + 
  labs(x='Sorted Patient Index', y='Resistivity Index', col='')

# From this we'll define an abnormal RI as anything below the 95% confidence interval
carotid$ri.abnormal <- numeric(length(carotid$ri))
carotid$ri.abnormal[carotid$ri.sort > carotid$ri.low.95] = 0
carotid$ri.abnormal[carotid$ri.sort <= carotid$ri.low.95] = 1

# Visualisation correlations between abnormal RI and abnormal PI
ggplot(data=carotid, aes(x=p_idx, y=PI.abnormal)) +
  geom_jitter(aes(col='PI'), width=0, height=.2) +
  geom_jitter(aes(y=ri.abnormal, col='RI'), width=0, height=.2)

ggplot(data=carotid, aes(x=PI.abnormal, y=ri.abnormal)) + 
  geom_jitter(aes(col=factor((ri.abnormal+PI.abnormal+1)%%2))) +
  geom_hline(lty=2, yintercept=.5) + 
  geom_vline(lty=2, xintercept=.5) + 
  labs(x='Abnormal PI', y='Abnormally Low RI', col='Correlates')

# Can abnormal PI predict abnormal RI?
stats <- data.frame(tp = sum(carotid$PI.abnormal + carotid$ri.abnormal == 2))
stats$tn = sum(carotid$PI.abnormal + carotid$ri.abnormal == 0)
stats$fp = sum(carotid$ri.abnormal == 1) - stats$tp
stats$fn = sum(carotid$ri.abnormal == 0) - stats$tn

stats$specificity <- stats$tn / (stats$tn + stats$fp)
stats$sensitivity <- stats$tp / (stats$tp + stats$fn)

stats

##### Which input parameters correlate most with PI ####

# Getting data
d <- Filter(function(x) length(unique(x))!=1, patient.data)
d$carotid.PI <- carotid$PI

set.seed(15022023)
sample.idx <- sample(c(TRUE, FALSE), nrow(d), replace=T, prob = c(.8, .2))
train <- d[sample.idx, ]
test <- d[!sample.idx, ]

num.predictors <- 175
best.subset <- regsubsets(carotid.PI ~ ., data=train, really.big=T, nvmax=num.predictors)
(results <- summary(best.subset))

# All
tibble(predictors = 1:(num.predictors+1),
       adj_R2 = results$adjr2,
       Cp = results$cp,
       BIC = results$bic) %>%
  gather(statistic, value, -predictors) %>%
  ggplot(aes(predictors, value, col = statistic)) +
  geom_line(show.legend = F) +
  geom_point(show.legend = F) +
  facet_wrap(~ statistic, scales = "free")

# Exhaustive
which.max(results$adjr2)
which.min(results$bic)
which.min(results$cp)

# Backward
backward <- regsubsets(carotid.PI ~ ., data=train, nvmax=num.predictors, method="backward")
which.max(summary(backward)$adjr2)
which.min(summary(backward)$bic)
which.min(summary(backward)$cp)

# Forward
forward <- regsubsets(carotid.PI ~ ., data=train, nvmax=num.predictors, method="forward")
which.max(summary(forward)$adjr2)
which.min(summary(forward)$bic)
which.min(summary(forward)$cp)

# Directly Estimating Test Error
test.m <- model.matrix(carotid.PI ~ ., data=test)
validation.errors <- vector("double", length = num.predictors)

for (i in 1:num.predictors) {
  coef.x <- coef(best.subset, id = i)
  pred.x <- test.m[, names(coef.x)] %*% coef.x
  validation.errors[i] <- mean((test$carotid.PI - pred.x)^2)
}

par(mfrow=c(1, 1))
plot(validation.errors, type="b")
which.min(validation.errors)
# Highly dependent on seed...

# Using cross validation
predict.regsubsets <- function(object, newdata, id, ...) {
 form <- as.formula(object$call[[2]])
 mat <- model.matrix(form, newdata)
 coefi <- coef(object, id = id)
 xvars <- names(coefi)
 mat[, xvars] %*% coefi
}

# k-fold cross validation
k <- 10
set.seed(15022023)
folds <- sample(1:k, nrow(d), replace=T)
cv.errors <- matrix(NA, k, num.predictors, dimnames = list(NULL, paste(1:num.predictors)))
for (j in 1:k) {
  # Perform best subset on rows not equal to j
  best.subset <- regsubsets(carotid.PI ~ ., d[folds != j, ], nvmax = num.predictors, really.big = T)
  
  # Performs cross validation
  for (i in 1:num.predictors) {
    pred.x <- predict.regsubsets(best.subset, d[folds == j, ], id = i)
    cv.errors[j, i] <- mean((d$carotid.PI[folds == j] - pred.x)^2)
  }
}

mean.cv.errors <- colMeans(cv.errors)
par(mfrow=c(1, 2))
plot(mean.cv.errors, type="b")
plot(mean.cv.errors, type="b", ylim=c(0, 1e-3))
(best.num.coef <- which.min(mean.cv.errors))

final.best <- regsubsets(carotid.PI ~ ., data=d, nvmax=num.predictors, really.big = T)
coef(final.best, best.num.coef) 

best.names<- names(coef(final.best, best.num.coef))
forward.names<- names(coef(regsubsets(carotid.PI ~ ., data=d, nvmax=num.predictors, method="forward"), best.num.coef))
backward.names<- names(coef(regsubsets(carotid.PI ~ ., data=d, nvmax=num.predictors, method="backward"), best.num.coef))
common.names <- intersect(intersect(best.names, forward.names), backward.names)

d$carotid.PI.abnormal <- numeric(length(d$carotid.PI))
d$carotid.PI.abnormal[d$carotid.PI < carotid$PI.up.95] = 0
d$carotid.PI.abnormal[d$carotid.PI >= carotid$PI.up.95] = 1

small.num.pred <- 10
small.names <- common.names[common.names != "(Intercept)"][1:small.num.pred]
for (i in small.names) {
 plot <- ggplot(data=d, aes(x=get(i), y=carotid.PI, col=factor(carotid.PI.abnormal))) +
    geom_point() +
   labs(x=i, y="Carotid Pressure Index", col="Abnormal PI")
 print(plot)
}
# Vessel radius seems to be an import factor so let's transform initial radius, final radius and length into volume

# Obtaining vessel volume
init.rad.cols <- colnames(d)[grepl("Initial.radius", colnames(d))]
fin.rad.cols <- colnames(d)[grepl("Final.radius", colnames(d))]
length.cols <- colnames(d)[grepl("Length", colnames(d))]
vessel.vol <- abs(d[, fin.rad.cols]^2 * pi - d[, init.rad.cols]^2 * pi) * d[, length.cols] * d[, "vessel_length_scale"]
colnames(vessel.vol) <- paste("Vessel Vol v", 1:dim(vessel.vol)[2], sep="")

# Forming the new dataframe with vessel volume
other.cols <- setdiff(colnames(d), c(init.rad.cols, fin.rad.cols, length.cols, "carotid.PI.abnormal", "vessel_length_scale"))
df <- data.frame(vessel.vol, d[, other.cols])

# k-fold cross validation
k <- 10
num.predictors <- 150
set.seed(15022023)
folds <- sample(1:k, nrow(df), replace=T)
cv.errors <- matrix(NA, k, num.predictors, dimnames = list(NULL, paste(1:num.predictors)))
for (j in 1:k) {
  # Perform best subset on rows not equal to j
  best.subset <- regsubsets(carotid.PI ~ ., df[folds != j, ], nvmax = num.predictors, method="backward")
  
  # Performs cross validation
  for (i in 1:num.predictors) {
    pred.x <- predict.regsubsets(best.subset, df[folds == j, ], id = i)
    cv.errors[j, i] <- mean((df$carotid.PI[folds == j] - pred.x)^2)
  }
}
mean.cv.errors <- colMeans(cv.errors)
par(mfrow=c(1, 1))
plot(mean.cv.errors, type="b")
(best.num.coef <- which.min(mean.cv.errors))

final.best <- regsubsets(carotid.PI ~ ., data=df, nvmax=num.predictors, method="backward")
coef(final.best, best.num.coef) 

df$carotid.PI.abnormal <- d$carotid.PI.abnormal

small.num.pred <- 50
(small.names <- setdiff(names(coef(final.best, small.num.pred)), "(Intercept)"))
for (i in small.names) {
 plot <- ggplot(data=df, aes(x=get(i), y=carotid.PI, col=factor(carotid.PI.abnormal))) +
    geom_point() +
   labs(x=i, y="Carotid Pressure Index", col="Abnormal PI")
 print(plot)
}

cor.scores <- numeric(ncol(df))
df$carotid.PI <- NULL
df$carotid.PI.abnormal <- NULL
for (i in 1:ncol(df)) {
  cor.scores[i] <- cor.test(df[, i], d$carotid.PI)$estimate
}
plot(cor.scores)
max.cor.idx <- which.max(cor.scores[1:length(cor.scores)])
names(df)[max.cor.idx]

##### Which input parameters correlate most with abnormal PI #####
min.max.norm <- function(x){(x - min(x))/(max(x) - mean(x))}

for (i in 1:ncol(df)) {
  cor.scores[i] <- cor.test(df[, i], d$carotid.PI.abnormal)$estimate
}
plot(cor.scores)
max.cor.idx <- which.max(cor.scores[1:length(cor.scores)])
names(df)[max.cor.idx]

df.norm <- data.frame(apply(df, 2, min.max.norm))

df.norm$carotid.PI.abnormal = factor(d$carotid.PI.abnormal)

set.seed(15022023)
sample.idx <- sample(c(TRUE, FALSE), nrow(df.norm), replace=T, prob = c(.8, .2))
train <- df.norm[sample.idx, ]
test <- df.norm[!sample.idx, ]

glm.x <- model.matrix(carotid.PI.abnormal ~ ., data=train)
m.cvfit <- cv.glmnet(glm.x, train$carotid.PI.abnormal, family='binomial')
summary(m.cvfit)
plot(m.cvfit)
cvfit.coefs <- coef(m.cvfit, s = "lambda.min")
coefs.df <- data.frame(coefs = as.numeric(cvfit.coefs)[3:length(cvfit.coefs)], names=names(train[1:(ncol(train)-1)]))
coefs.idx <- sort(abs(coefs.df$coefs), decreasing=T, index.return=T)$ix

# Finds the best coefficients that minimise lambda
best.coef.names <- coefs.df$names[coefs.idx[1:m.cvfit$index[1]]]
pred.prob <- predict(m.cvfit, newx = model.matrix(carotid.PI.abnormal ~ ., data=test))
test$pred.carotid.PI.abnormal <- ifelse(pred.prob > .5, 1, 0)
(ctab.test <- table(test$carotid.PI.abnormal, test$pred.carotid.PI.abnormal))

rsq.scores <- numeric(length(best.coef.names))
for (i in 1:length(rsq.scores)) {
  str.tmp <- paste(" + ", setdiff(best.coef.names, best.coef.names[i]), sep="", collapse="")
  form.tmp <- as.formula(glue("carotid.PI.abnormal ~ ", str.tmp)) 
  m.tmp <- glm(form.tmp, family='binomial', data=train)  
  rsq.scores[i] <- pR2(m.tmp)['McFadden']
}

best.coefs <- data.frame(names = best.coef.names, rsq = rsq.scores)
ggplot(data=best.coefs, aes(x=names, y=rsq)) + 
  geom_bar(stat='identity') +
  coord_flip()

# Find the least number of coefficients whilst still being 1sd away from lambda.min
best.coef.names <- coefs.df$names[coefs.idx[1:m.cvfit$index[2]]]

rsq.scores <- numeric(length(best.coef.names))
for (i in 1:length(rsq.scores)) {
  str.tmp <- paste(" + ", setdiff(best.coef.names, best.coef.names[i]), sep="", collapse="")
  form.tmp <- as.formula(glue("carotid.PI.abnormal ~ ", str.tmp)) 
  m.tmp <- glm(form.tmp, family='binomial', data=train)  
  rsq.scores[i] <- pR2(m.tmp)['McFadden']
}

best.coefs <- data.frame(names = best.coef.names, rsq = rsq.scores)
ggplot(data=best.coefs, aes(x=names, y=rsq)) + 
  geom_bar(stat='identity') +
  coord_flip()
# It seems like the pulse_coef_1 is the most influential factor
df$carotid.PI <- d$carotid.PI
df$carotid.PI.abnormal <- factor(d$carotid.PI.abnormal)
ggplot(data=df, aes(x=pulse_coef_1, y=carotid.PI, col=carotid.PI.abnormal)) +
  geom_point() +
  geom_hline(lty=2, aes(yintercept=carotid$PI.up.95, col="Abnormal PI\nThreshold")) + 
  labs(x="Aortic Inflow Pulse Coefficient 1", y="Carotid Pressure Index", col="Abnormal PI") 