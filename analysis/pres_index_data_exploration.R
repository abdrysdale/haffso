# Pressure index analysis
# 25/01/2023
# by Alex Drysdale

library(fitdistrplus)
library(ggplot2)
library(gridExtra)

# Loads data
d <- read.csv('../data/adan56_pi.csv')
head(d)
summary(d)

# Image save dimensions (in pixels)
h <- 544
w <- 906

### Overview ###
# Pressure index 
par(mfrow=c(1,3))
hist(d$Pressure.Index, xlab='Pressure Index', main='Histogram', freq=F, ylim=c(0, max(density(d$Pressure.Index)$y)))
lines(density(d$Pressure.Index), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(d$Pressure.Index)
qqline(d$Pressure.Index, col='red')

descdist(d$Pressure.Index)

title("Pressure Index", line=-1, outer=T)
dev.copy(png, '../figures/adan56_pres_index_data/pi_overview.png', width=w, height=h)
dev.off()

# Log pressure index
log.pi <- log(d$Pressure.Index)
hist(log.pi, xlab='Logarithm of Pressure Index', main='Histogram', freq=F, ylim=c(0, max(density(log.pi)$y)))
lines(density(log.pi), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(log.pi)
qqline(log.pi, col='red')

descdist(log.pi)

title("Logarithm of Pressure Index", line=-1, outer=T)
dev.copy(png, '../figures/adan56_pres_index_data/logpi_overview.png', width=w, height=h)
dev.off()

### Vessel distribution comparison ###
v.dat <- data.frame(vessel=unique(d$Vessel.Index))
v.log.mean <- numeric(length(v.dat$vessel))
v.log.sd <- numeric(length(v.dat$vessel))
v.mean <- numeric(length(v.dat$vessel))
v.sd <- numeric(length(v.dat$vessel))
j <- 1
for (v in v.dat$vessel){
  v.log.mean[j] <- mean(log(d$Pressure.Index[d$Vessel.Index == v]))
  v.log.sd[j] <- sd(log(d$Pressure.Index[d$Vessel.Index == v]))
  v.mean[j] <- mean(d$Pressure.Index[d$Vessel.Index == v])
  v.sd[j] <- sd(d$Pressure.Index[d$Vessel.Index == v])
  j <- j + 1
}
v.dat$mean <- v.mean
v.dat$sd <- v.sd
v.dat$log.mean <- v.log.mean
v.dat$log.sd <- v.log.sd

# Plots results
# Mean
par(mfrow=c(2,3))
hist(v.dat$mean, xlab='Vessel PI mean', main='Histogram', freq=F)
lines(density(v.dat$mean), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$mean)
qqline(v.dat$mean, col='red')

descdist(v.dat$mean)
title("Vessel PI means", line=-1, outer=T)

# Log mean
hist(v.dat$log.mean, xlab='Vessel log(PI) mean', main='Histogram', freq=F)
lines(density(v.dat$log.mean), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$log.mean)
qqline(v.dat$log.mean, col='red')

descdist(v.dat$log.mean)
title("Vessel log(PI) means", line=-22, outer=T)

dev.copy(png, '../figures/adan56_pres_index_data/vessel_dist_overview_mean.png', width=w, height=h)
dev.off()

# Standard Deviation
par(mfrow=c(2,3))
fig.size <- par()$fin
hist(v.dat$sd, xlab='Vessel PI sd', main='Histogram', freq=F)
lines(density(v.dat$sd), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$sd)
qqline(v.dat$sd, col='red')

descdist(v.dat$sd)
title("Vessel PI Standard Deviations", line=-1, outer=T)

# Log standard deviation
hist(v.dat$log.sd, xlab='Vessel log(PI) sd', main='Histogram', freq=F)
lines(density(v.dat$log.sd), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$log.sd)
qqline(v.dat$log.sd, col='red')

descdist(v.dat$log.sd)
title("Vessel log(PI) Standard Deviations", line=-22, outer=T)

dev.copy(png, '../figures/adan56_pres_index_data/vessel_dist_overview_sd.png', width=w, height=h)
dev.off()

# Summary
# PI
legend.col <- c('2' = 'Carotid', '3' = 'Femoral')
plot.mean <- ggplot(v.dat, aes(x=mean)) + geom_histogram(aes(y=after_stat(density)), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = mean[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = mean[60], color='Femoral')) +
  guides(color='none') + 
  labs(x='Vessel Pressure Index Means', y='Density')

plot.sd <- ggplot(v.dat, aes(x=sd)) + geom_histogram(aes(y=after_stat(density)), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sd[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sd[60], color='Femoral')) +
  labs(x='Vessel Pressure Index Standard Deviations', y='Density')

# Log PI
plot.log.mean <- ggplot(v.dat, aes(x=log.mean)) + geom_histogram(aes(y=after_stat(density)), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = log.mean[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = log.mean[60], color='Femoral')) +
  guides(color='none') + 
  labs(x='Vessel log(Pressure Index) Means', y='Density')

plot.log.sd <- ggplot(v.dat, aes(x=log.sd)) + geom_histogram(aes(y=after_stat(density)), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = log.sd[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = log.sd[60], color='Femoral')) +
  guides(color='none') + 
  labs(x='Vessel log(Pressure Index) Standard Deviations', y='Density')

plot <- grid.arrange(plot.mean, plot.sd, plot.log.mean, plot.log.sd, nrow=2, ncol=2,
             top='Vessel Distribution Parameters')
ggsave('../figures/adan56_pres_index_data/vessel_dist_overview_summary.png', plot)