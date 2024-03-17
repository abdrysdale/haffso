# Calculates the blood pressure distribution values from: https://www.nature.com/articles/jhh201385/tables/1
# 24/02/2023
# by Alex Drysdale

library(ggplot2)

n <- c(1344, 1728, 2821, 3232, 2723, 1706, 317)
sys.mean <- c(123.8, 126.5, 130.5, 135.2, 139.2, 140.5, 141.7)
sys.sd <- c(14.7, 14.7, 16.8, 17.8, 18.6, 18.9, 19.0)
dia.mean <- c(77.2, 80.1, 82.6, 83.1, 81.9, 80.3, 79)
dia.sd <- c(10.0, 9.8, 10.7, 10.2, 10.2, 10.6, 10.7)

num.sim <- 1000
global.sys <- matrix(nrow=num.sim, ncol=sum(n))
global.dia <- matrix(nrow=num.sim, ncol=sum(n))
global.pulse_pres <- matrix(nrow=num.sim, ncol=sum(n))
for (j in 1:num.sim) {
	for (i in 1:length(n)) {
	  indexes <- (sum(n[1:i]) - n[i] + 1):sum(n[1:i])
		global.sys[j, indexes] <- rnorm(n[i], mean = sys.mean[i], sd = sys.sd[i])
		global.dia[j, indexes] <- rnorm(n[i], mean = dia.mean[i], sd = dia.sd[i])
		global.pulse_pres[j, indexes] <- global.sys[j, indexes] - global.dia[j, indexes]
	}
}
mmHg2Pa <- 133.32237

dist <- data.frame(sys.mean = mean(global.sys))
dist$sys.sd <- sd(global.sys)
dist$dia.mean <- mean(global.dia)
dist$dia.sd <- sd(global.dia)
dist$pulse.mean <- mean(global.pulse_pres)
dist$pulse.sd <- sd(global.pulse_pres)

print("mmHg:")
print(dist)

# Mean pulse pressure corroborates well with: https://doi.org/10.1161/01.STR.30.3.550 (52.7±13.4)
# however, sd seems to high as diastolic and systolic were assumed independent.
# however, this was older patients (59-71)

print("Pa:")
print(dist * mmHg2Pa)

##### Relationship between systolic and pulse pressure #####
N <- 10000
d <- data.frame(
  sys.seq = seq(min(global.sys), max(global.sys), length.out=N),
  dia.seq = seq(min(global.dia), max(global.dia), length.out=N)
)

d$sys <- dnorm(d$sys.seq, mean=dist$sys.mean, sd=dist$sys.sd)
d$dia <- dnorm(d$dia.seq, mean=dist$dia.mean, sd=dist$dia.sd)

sys.sim <- rnorm(N, mean=dist$sys.mean, sd=dist$sys.sd)
dia.sim <- numeric(N)
scale <- (dist$sys.mean - dist$dia.mean) / dist$sys.mean
for (i in 1:N) {
  dia.sim[i] <- sys.sim[i] - rnorm(1, mean=sys.sim[i] * scale, sd=dist$sys.sd * (scale ** 2))
}
d$dia.sim <- dia.sim

ggplot(data=d, aes(x=dia.sim)) +
  geom_freqpoly(stat='density', aes(col="Dia (sim)")) +
  geom_line(aes(x=sys.seq, y=sys, col="Sys")) +
  geom_line(aes(x=dia.seq, y=dia, col="Dia (pop)"))
