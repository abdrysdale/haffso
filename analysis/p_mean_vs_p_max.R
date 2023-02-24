# Comparing P_mean index to P_max index
# 22/02/2023
# by Alex Drysdale

library(ggplot2)

rm(list = ls())

# Key
# PI.mu -> Pressure Index (P_max - P_min) / P_mean
# PI.mx -> Pressure Index (P_max - P_min) / P_max

carotid.idx <- 4
femoral.idx <- 72

PI.mu.data <- read.csv('../data/adan56_pi_mean.csv')
PI.mx.data <- read.csv('../data/adan56_pi.csv')
patient.data <- read.csv('../data/adan56_patient_data.csv')

#### Is PI-mean a good predictor for PI-max? ####

PI <- data.frame(mean=PI.mu.data$Pressure.Index, max=PI.mx.data$Pressure.Index)

m0 <- lm(max ~ 1, data=PI)
m <- lm(max ~ mean, data=PI)
summary(m)
anova(m0, m)
AIC(m0, m)

pred <- data.frame(mean = seq(min(PI$mean), max(PI$mean), 0.01))
pred$max <- predict(m, newdata=pred)

ggplot(data=PI, aes(x=mean, y=max)) + 
  geom_point(aes(col="Data")) +
  geom_line(lty=2, data=pred, aes(x=mean, y=max, col="Model")) + 
  labs(x="PI-mean", y="PI-max")

# Thus PI-mean is a very good predictor (Adj R-sq = .987) of PI-max - but not perfect.

#### Are the distributions of PI-max and PI-mean similar? ####

### Summary 
# Max
par(mfrow=c(2,3))
hist(PI$max, xlab='PI-max', main='Histogram', freq=F, ylim=c(0, max(density(PI$max)$y)))
lines(density(PI$max), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(PI$max)
qqline(PI$max, col='red')

descdist(PI$max)

# Mean
hist(PI$mean, xlab='PI-mean', main='Histogram', freq=F, ylim=c(0, max(density(PI$mean)$y)))
lines(density(PI$mean), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(PI$mean)
qqline(PI$mean, col='red')

descdist(PI$mean)

title("Pressure Index", line=-1, outer=T)

### Summary: Log
# Max
PI$max.log <- log(PI$max)
PI$mean.log <- log(PI$mean)
hist(PI$max.log, xlab='PI-max.log', main='Histogram', freq=F, ylim=c(0, max(density(PI$max.log)$y)))
lines(density(PI$max.log), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(PI$max.log)
qqline(PI$max.log, col='red')

descdist(PI$max.log)

# Mean
hist(PI$mean.log, xlab='PI-mean.log', main='Histogram', freq=F, ylim=c(0, max(density(PI$mean.log)$y)))
lines(density(PI$mean.log), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(PI$mean.log)
qqline(PI$mean.log, col='red')

descdist(PI$mean.log)

title("Log Pressure Index", line=-1, outer=T)

### Comparison of distributions
par(mfrow=c(1,1))
qqplot(PI$mean, PI$max)

ks.test(PI$max, PI$mean)
t.test(PI$max.log, PI$mean.log)

# In terms of comparing the distributions, we fail to reject the null hypothesis that these two index types come
# from different distributions.