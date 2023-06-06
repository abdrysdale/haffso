# Exploring the predictors for high blood pressure 
# 03/06/2023
# by Alex Drysdale

library(DBI)
library(ggplot2)
library(gridExtra)

barye2mmHg = 7.50061683 / 1e4

con <- dbConnect(RSQLite::SQLite(), dbname="/home/al/data/adan56_spd_physiological.sqlite3")
dbListTables(con)

#### Ascending Aorta ####
query <- paste(
  "SELECT cs.patient_id, gf.youngs_modulus, gf.pulse_duration, MAX(cs.pressure), MIN(cs.pressure)",
  "FROM continuous_solution cs", 
  "LEFT JOIN global_features gf ON cs.patient_id = gf.id",
  "WHERE cs.vessel_id == 22 AND cs.pressure > 0 AND cs.pressure < 4e6",
  "GROUP BY cs.patient_id", sep=" ")
d <- dbGetQuery(con, query)
d$sys = as.numeric(d$`MAX(cs.pressure)`) * barye2mmHg
d$dia = as.numeric(d$`MIN(cs.pressure)`) * barye2mmHg

##### Young's Modulus ######

# Visualise the results
sys.plot <- ggplot(data=d, aes(x=youngs_modulus, y=sys)) +
  geom_point(col="blue") +
  labs(x="Young's Modulus", y="Systolic Pressure (mmHg)", title="Ascending Aorta")
dia.plot <- ggplot(data=d, aes(x=youngs_modulus, y=dia)) +
  geom_point(col="red") +
  labs(x="Young's Modulus", y="Diastolic Pressure (mmHg)", title="Ascending Aorta")
grid.arrange(sys.plot, dia.plot, ncol=2)

# Fitting a linear model
m.sys.0 <- lm(sys ~ 1, data=d)
m.sys.E <- lm(sys ~ youngs_modulus, data=d)
anova(m.sys.0, m.sys.E)
AIC(m.sys.0, m.sys.E)

m.dia.0 <- lm(dia ~ 1, data=d)
m.dia.E <- lm(dia ~ youngs_modulus, data=d)
anova(m.dia.0, m.dia.E)
AIC(m.dia.0, m.dia.E)
print(m.dia.E)

# Systolic shows no correlation with Young's modulus and diastolic shows mild correlation for
# an inverse relationship.

##### Pulse Pressure Duration #####

# Visualise the results
sys.plot <- ggplot(data=d, aes(x=pulse_duration, y=sys)) +
  geom_point(col="blue") +
  labs(x="Inflow Pulse Duration", y="Systolic Pressure (mmHg)", title="Ascending Aorta")
dia.plot <- ggplot(data=d, aes(x=pulse_duration, y=dia)) +
  geom_point(col="red") +
  labs(x="Inflow Pulse Duration", y="Diastolic Pressure (mmHg)", title="Ascending Aorta")
grid.arrange(sys.plot, dia.plot, ncol=2)

# Fitting a linear model
m.sys.0 <- lm(sys ~ 1, data=d)
m.sys.pd <- lm(sys ~ pulse_duration, data=d)
anova(m.sys.0, m.sys.pd)
AIC(m.sys.0, m.sys.pd)

m.dia.0 <- lm(dia ~ 1, data=d)
m.dia.pd <- lm(dia ~ pulse_duration, data=d)
anova(m.dia.0, m.dia.pd)
AIC(m.dia.0, m.dia.pd)

# Pulse pressure duration seems to have no effect either

##### Posterior Intercostal Right T6 vascular bed resistance #####

query <- paste(
  "SELECT cs.patient_id, vf.vessel_id, vf.windkessel_R, vf.windkessel_C, MAX(cs.pressure), MIN(cs.pressure)",
  "FROM continuous_solution cs", 
  "LEFT JOIN vessel_features vf ON cs.patient_id = vf.patient_id",
  "WHERE cs.vessel_id == 22 AND cs.pressure > 0 AND cs.pressure < 4e6",
  "AND vf.windkessel_R > 0 AND vf.windkessel_C > 0 AND vf.vessel_id == 33",
  "GROUP BY cs.patient_id", sep=" ")
d <- dbGetQuery(con, query)
d$sys = as.numeric(d$`MAX(cs.pressure)`) * barye2mmHg
d$dia = as.numeric(d$`MIN(cs.pressure)`) * barye2mmHg

# Visualise the results
sys.plot <- ggplot(data=d, aes(x=windkessel_R, y=sys)) +
  geom_point(col="blue") +
  labs(x="Posterior Intercostal Windkessel Resistance (Ohms)", y="Systolic Pressure (mmHg)", title="Ascending Aorta")
dia.plot <- ggplot(data=d, aes(x=windkessel_R, y=dia)) +
  geom_point(col="red") +
  labs(x="Posterior Intercostal Windessel Resistance (Ohms)", y="Diastolic Pressure (mmHg)", title="Ascending Aorta")
grid.arrange(sys.plot, dia.plot, ncol=2)

# Fitting a linear model
m.sys.0 <- lm(sys ~ 1, data=d)
m.sys.piwr <- lm(sys ~ windkessel_R, data=d)
anova(m.sys.0, m.sys.piwr)
AIC(m.sys.0, m.sys.piwr)

m.dia.0 <- lm(dia ~ 1, data=d)
m.dia.piwr <- lm(dia ~ windkessel_R, data=d)
anova(m.dia.0, m.dia.piwr)
AIC(m.dia.0, m.dia.piwr)

# Both seem very good predictors!

##### Posterior Intercostal Right T6 vascular bed compliance #####

# Visualise the results
sys.plot <- ggplot(data=d, aes(x=windkessel_C, y=sys)) +
  geom_point(col="blue") +
  labs(x="Posterior Intercostal Windkessel Compliance (F)", y="Systolic Pressure (mmHg)", title="Ascending Aorta")
dia.plot <- ggplot(data=d, aes(x=windkessel_C, y=dia)) +
  geom_point(col="red") +
  labs(x="Posterior Intercostal Windessel Compliance (F)", y="Diastolic Pressure (mmHg)", title="Ascending Aorta")
grid.arrange(sys.plot, dia.plot, ncol=2)

# Fitting a linear model
m.sys.0 <- lm(sys ~ 1, data=d)
m.sys.piwc <- lm(sys ~ windkessel_C, data=d)
anova(m.sys.0, m.sys.piwc)
AIC(m.sys.0, m.sys.piwc)

m.dia.0 <- lm(dia ~ 1, data=d)
m.dia.piwc <- lm(dia ~ windkessel_C, data=d)
anova(m.dia.0, m.dia.piwc)
AIC(m.dia.0, m.dia.piwc)

# Less obvious predictors but still seems a reasonably good predictor.

##### General Vascular Bed Resistance #####
query <- paste(
  "SELECT vf.patient_id, vf.vessel_id, vf.windkessel_R, vf.windkessel_C, p.p_max, p.p_min",
  "FROM (SELECT patient_id, MAX(pressure) AS p_max, MIN(pressure) AS p_min FROM continuous_solution",
  "WHERE vessel_id == 22 AND pressure > 0 AND pressure < 4e6",
  "GROUP BY patient_id) p",
  "INNER JOIN vessel_features vf ON p.patient_id = vf.patient_id",
  "WHERE vf.windkessel_R > 0 AND vf.windkessel_C > 0",
  sep=" ")
d <- dbGetQuery(con, query)
d$sys = as.numeric(d$p_max) * barye2mmHg
d$dia = as.numeric(d$p_min) * barye2mmHg

# Visualise correlations 
df.cor <- data.frame(vb=unique(d$vessel_id)) # Vasculature beds
num.vb <- length(df.cor$vb) # Number of vasculature beds
df.cor$sys <- numeric(num.vb)
df.cor$dia <- numeric(num.vb)
for (i in 1:num.vb){
  d.tmp <- subset(d, vessel_id==df.cor$vb[i])
  df.cor$sys[i] <- cor(d.tmp$sys, d.tmp$windkessel_R)
  df.cor$dia[i] <- cor(d.tmp$dia, d.tmp$windkessel_R)
}

ggplot(data=df.cor, aes(x=vb, y=sys)) +
  geom_point(aes(col="Systolic")) +
  geom_point(aes(y=dia, col="Diastolic")) +
  labs(x="Vascular Bed Index", y="Correlation to ascending aorta pressure", col="", title="Resistance")

names <- dbGetQuery(con, "SELECT id, name FROM vessel_info")
df.cor$names <- subset(names, id %in% df.cor$vb)$name

sys.sort.idx <- sort(df.cor$sys, decreasing=TRUE, index.return=TRUE)$ix
print(df.cor$names[sys.sort.idx])
dia.sort.idx <- sort(df.cor$dia, decreasing=TRUE, index.return=TRUE)$ix
print(df.cor$names[dia.sort.idx])

##### General Vascular Bed Compliance

# Visualise correlations 
df.cor <- data.frame(vb=unique(d$vessel_id)) # Vasculature beds
num.vb <- length(df.cor$vb) # Number of vasculature beds
df.cor$sys <- numeric(num.vb)
df.cor$dia <- numeric(num.vb)
for (i in 1:num.vb){
  d.tmp <- subset(d, vessel_id==df.cor$vb[i])
  df.cor$sys[i] <- cor(d.tmp$sys, d.tmp$windkessel_C)
  df.cor$dia[i] <- cor(d.tmp$dia, d.tmp$windkessel_C)
}

ggplot(data=df.cor, aes(x=vb, y=sys)) +
  geom_point(aes(col="Systolic")) +
  geom_point(aes(y=dia, col="Diastolic")) +
  labs(x="Vascular Bed Index", y="Correlation to ascending aorta pressure", col="", title="Compliance")

names <- dbGetQuery(con, "SELECT id, name FROM vessel_info")
df.cor$names <- subset(names, id %in% df.cor$vb)$name

sys.sort.idx <- sort(df.cor$sys, decreasing=TRUE, index.return=TRUE)$ix
print(df.cor$names[sys.sort.idx])
dia.sort.idx <- sort(df.cor$dia, decreasing=TRUE, index.return=TRUE)$ix
print(df.cor$names[dia.sort.idx])