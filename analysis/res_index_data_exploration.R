# Resistivity Index Data Exploration
# 26/01/2023
# by Alex Drysdale

library(fitdistrplus)
library(ggplot2)
library(gridExtra)

# Loads data
d <- read.csv('../data/adan56_ri.csv')
head(d)
summary(d)

# Image save dimensions (in pixels)
h <- 544
w <- 906

### Overview ###
# Resistivity index 
par(mfrow=c(1,3))
hist(d$Resistivity.Index, xlab='Resistivity Index', main='Histogram', freq=F, ylim=c(0, max(density(d$Resistivity.Index)$y)))
lines(density(d$Resistivity.Index), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(d$Resistivity.Index)
qqline(d$Resistivity.Index, col='red')

descdist(d$Resistivity.Index)

title("Resistivity Index", line=-1, outer=T)
dev.copy(png, '../figures/adan56_res_index_data/ri_overview.png', width=w, height=h)
dev.off()

# sqrt resistivity index
sqrt.ri <- sqrt(d$Resistivity.Index)
hist(sqrt.ri, xlab='Square root of Resistivity Index', main='Histogram', freq=F, ylim=c(0, max(density(sqrt.ri)$y)))
lines(density(sqrt.ri), col='blue')
legend('topright', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(sqrt.ri)
qqline(sqrt.ri, col='red')

descdist(sqrt.ri)

title("Square root of Resistivity Index", line=-1, outer=T)
dev.copy(png, '../figures/adan56_res_index_data/sqrtri_overview.png', width=w, height=h)
dev.off()

# Numerical test for normality
shapiro.test(sample(d$Resistivity.Index, 5000))
shapiro.test(sqrt(sample(d$Resistivity.Index, 5000)))
# sqrt(RI) is more normal

### Vessel distribution comparison ###
v.dat <- data.frame(vessel=unique(d$Vessel.Index))
v.sqrt.mean <- numeric(length(v.dat$vessel))
v.sqrt.sd <- numeric(length(v.dat$vessel))
v.mean <- numeric(length(v.dat$vessel))
v.sd <- numeric(length(v.dat$vessel))
j <- 1
for (v in v.dat$vessel){
  v.sqrt.mean[j] <- mean(sqrt(d$Resistivity.Index[d$Vessel.Index == v]))
  v.sqrt.sd[j] <- sd(sqrt(d$Resistivity.Index[d$Vessel.Index == v]))
  v.mean[j] <- mean(d$Resistivity.Index[d$Vessel.Index == v])
  v.sd[j] <- sd(d$Resistivity.Index[d$Vessel.Index == v])
  j <- j + 1
}
v.dat$mean <- v.mean
v.dat$sd <- v.sd
v.dat$sqrt.mean <- v.sqrt.mean
v.dat$sqrt.sd <- v.sqrt.sd

# Plots results
# Mean
par(mfrow=c(2,3))
hist(v.dat$mean, xlab='Vessel RI mean', main='Histogram', freq=F)
lines(density(v.dat$mean), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$mean)
qqline(v.dat$mean, col='red')

descdist(v.dat$mean)
title("Vessel RI means", line=-1, outer=T)

# sqrt mean
hist(v.dat$sqrt.mean, xlab='Vessel sqrt(RI) mean', main='Histogram', freq=F)
lines(density(v.dat$sqrt.mean), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$sqrt.mean)
qqline(v.dat$sqrt.mean, col='red')

descdist(v.dat$sqrt.mean)
title("Vessel sqrt(RI) means", line=-22, outer=T)

dev.copy(png, '../figures/adan56_res_index_data/vessel_dist_overview_mean_ri.png', width=w, height=h)
dev.off()

# Standard Deviation
par(mfrow=c(2,3))
fig.size <- par()$fin
hist(v.dat$sd, xlab='Vessel RI sd', main='Histogram', freq=F)
lines(density(v.dat$sd), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$sd)
qqline(v.dat$sd, col='red')

descdist(v.dat$sd)
title("Vessel RI Standard Deviations", line=-1, outer=T)

# sqrt standard deviation
hist(v.dat$sqrt.sd, xlab='Vessel sqrt(RI) sd', main='Histogram', freq=F)
lines(density(v.dat$sqrt.sd), col='blue')
legend('topleft', c('Histogram', 'Density'), fill=c('grey', NA), border=0, lty=c(NA, 1), col=c('grey', 'blue'),
       merge=T)

qqnorm(v.dat$sqrt.sd)
qqline(v.dat$sqrt.sd, col='red')

descdist(v.dat$sqrt.sd)
title("Vessel sqrt(RI) Standard Deviations", line=-22, outer=T)

dev.copy(png, '../figures/adan56_res_index_data/vessel_dist_overview_sd_ri.png', width=w, height=h)
dev.off()

# Summary
# RI
legend.col <- c('2' = 'Carotid', '3' = 'Femoral')
plot.mean <- ggplot(v.dat, aes(x=mean)) + geom_histogram(aes(y=..density..), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = mean[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = mean[60], color='Femoral')) +
  guides(color='none') + 
  labs(x='Vessel Resistivity Index Means', y='Density')

plot.sd <- ggplot(v.dat, aes(x=sd)) + geom_histogram(aes(y=..density..), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sd[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sd[60], color='Femoral')) +
  labs(x='Vessel Resistivity Index Standard Deviations', y='Density')

# sqrt RI
plot.sqrt.mean <- ggplot(v.dat, aes(x=sqrt.mean)) + geom_histogram(aes(y=..density..), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sqrt.mean[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sqrt.mean[60], color='Femoral')) +
  guides(color='none') + 
  labs(x='Vessel sqrt(Resistivity Index) Means', y='Density')

plot.sqrt.sd <- ggplot(v.dat, aes(x=sqrt.sd)) + geom_histogram(aes(y=..density..), col='white') + 
  geom_density(lty=1, linewidth=2, color=3) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sqrt.sd[5], color='Carotid')) +
  geom_vline(lty=2, linewidth=1.2, aes(xintercept = sqrt.sd[60], color='Femoral')) +
  guides(color='none') + 
  labs(x='Vessel sqrt(Resistivity Index) Standard Deviations', y='Density')

plot <- grid.arrange(plot.mean, plot.sd, plot.sqrt.mean, plot.sqrt.sd, nrow=2, ncol=2,
             top='Vessel Distribution Parameters')
ggsave('../figures/adan56_res_index_data/vessel_dist_overview_summary_ri.png', plot)