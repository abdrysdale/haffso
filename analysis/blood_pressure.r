# Calculates the blood pressure distribution values from: https://www.nature.com/articles/jhh201385/tables/1
# 24/02/2023
# by Alex Drysdale

n <- c(1344, 1728, 2821, 3232, 2723, 1706, 317)
sys.mean <- c(123.8, 126.5, 130.5, 135.2, 139.2, 140.5, 141.7)
sys.sd <- c(14.7, 14.7, 16.8, 17.8, 18.6, 18.9, 19.0)
dia.mean <- c(77.2, 80.1, 82.6, 83.1, 81.9, 80.3, 79)
dia.sd <- c(10.0, 9.8, 10.7, 10.2, 10.2, 10.6, 10.7)

num.sim <- 1000
global.sys <- matrix(nrow=num.sim, ncol=sum(n))
global.dia <- matrix(nrow=num.sim, ncol=sum(n))
for (j in 1:num.sim) {
	for (i in 1:length(n)) {
		global.sys[j, (sum(n[1:i]) - n[i] + 1):sum(n[1:i])] <- rnorm(n[i], mean = sys.mean[i], sd = sys.sd[i])
		global.dia[j, (sum(n[1:i]) - n[i] + 1):sum(n[1:i])] <- rnorm(n[i], mean = dia.mean[i], sd = dia.sd[i])
	}
}
mmHg2Pa <- 133.32237

dist <- data.frame(sys.mean = mean(global.sys))
dist$sys.sd <- sd(global.sys)
dist$dia.mean <- mean(global.dia)
dist$dia.sd <- sd(global.dia)

print("mmHg:")
print(dist)

print("Pa:")
print(dist * mmHg2Pa)
