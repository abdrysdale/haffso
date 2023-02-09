# Which (hyper-) parameters have the biggest effect on model performance
# 19/01/2023
# by Alex Drysdale

# Imports libraries
library(fitdistrplus)
library(ggplot2)
library(glue)
library(DBI)

# Clears environment variables
rm(list=ls())

table='adan56_mesh_lingresnet_v4'
con <- dbConnect(RSQLite::SQLite(),dbname=glue('../data/models/', table, '.sqlite3'))
d0 <- dbReadTable(con, table)
d0 <- d0[d0$file__model_saved == 1,] # Only saved models

# Converts channels to model mean number channels
channel.sum <- function(x){sum(as.numeric(unlist(strsplit(gsub('[^[:alnum:] ]','', x), " ")))) }
channels <- matrix(d0$model__layers__channels, ncol=1)

# Keeps only columns needed for analysis
d <- data.frame(matrix(ncol = 0, nrow = length(channels)))
d$num.channels <- apply(channels, 1, channel.sum)
d$lin.fin <- d0$model__layers__lin_fin
d$dropout <- d0$model__dropout
d$epochs <- d0$train__epochs
d$weight.decay <- d0$train__optim_kwargs__weight_decay
d$lr <- d0$train__learning_rate
d$cv.score <- d0$train__cv_score

# Drops the columns not needed for analysis

head(d)
summary(d)

### Exploring distribution of cv scores ###
par(mfrow=c(1,2))
hist(d$cv.score, xlab='cv score', main='Histogram of cv scores', freq=F)
lines(density(d$cv.score))
qqnorm(d$cv.score)
qqline(d$cv.score, col='red')
shapiro.test(d$cv.score)
# Hence the cv scores are not normally distributed
# as rejected by the Shapiro-Wilk normality test (p < 2.2e-16)

# Lets see if by removing the poor performing models
# the distribution becomes normal
top.cv.score <- d$cv.score[d$cv.score > mean(d$cv.score) + sd(d$cv.score)]
par(mfrow=c(1,2))
hist(top.cv.score, xlab='cv score', main='Histogram of cv scores', freq=F)
lines(density(top.cv.score))
qqnorm(top.cv.score)
qqline(top.cv.score, col='red')
shapiro.test(top.cv.score)

# Lets see if by removing the more poor performing models
# the distribution becomes normal
better.cv.score <- d$cv.score[d$cv.score > mean(d$cv.score)]
par(mfrow=c(1,2))
hist(better.cv.score, xlab='cv score', main='Histogram of cv scores', freq=F)
lines(density(better.cv.score))
qqnorm(better.cv.score)
qqline(better.cv.score, col='red')
shapiro.test(better.cv.score)

# Truncating the dataset doesn't seem to help, lets try different link functions
descdist(d$cv.score, discrete = F)
descdist(log(d$cv.score), discrete = F)

hist(d$cv.score)
hist(log(d$cv.score))
shapiro.test(log(d$cv.score))
# Shaprio Test may result can be bias against large datasets always producing statistically significant 
# results, hence qqplots may be more appropriate
qqnorm(d$cv.score)
qqline(d$cv.score, col='red')
qqnorm(log(d$cv.score))
qqline(log(d$cv.score), col='red')
# From these results, it seems that taking the log of the cv scores may be more appropriate
d$log.score <- log(d$cv.score)

### Fitting a model ###
# Does a simple linear model caputre the relationship between parameters and cv score?
m0 <- lm(log.score ~ . - cv.score, data=d)
summary(m0)
# It seems this basic linear model (with no interaction) does surprisingly okay R-squared > 0.4
# Considering the simplicity of course
# Straight off the bat it seems that weight decay has very little effect on the model performance.
# Everything else seems statistically significant with lin.fin having the least significance out of the
# rest.
# Lets try a model with interaction
m1 <- lm(log.score ~ num.channels * dropout * lr * epochs + lin.fin, data=d)
summary(m1)
# Interestingly lin.fin can't be interact with num.channels because of singularities.
# As I can't see the relationship between these two parameters I can only assume it's in my data generation
# that a correlation has occurred.
# The model with interaction has an improved R-squared > 0.5
anova(m0, m1)
# ANOVA reveals that the models are statistically different.

# Another interesting point is that dropout with interaction seems to increase dropout's coefficients'
# p-value to > .5 hence it might be best to remove interaction with dropout
m2 <- lm(log.score ~ num.channels * lr * epochs + lin.fin + dropout, data=d)
summary(m2)
anova(m1, m2)
AIC(m1, m2)
# The model with dropout interaction (m1) seems to be the better fit.
# Some variables might have non-linear responses
# Quadratic relationship:
#   - num.channels
# Logarithmic:
#   - epochs
# Lets test these one at a time
m3 <- lm(log.score ~ num.channels * lr * epochs * dropout + I(num.channels ^ 2)+ lin.fin, data=d)
summary(m3)
anova(m1, m3)
AIC(m1, m3)
# Minor improvements with the squared term for the number of channels, what about if we include as a 
# independent variable with interaction?
m4 <- lm(log.score ~ num.channels * lr * epochs * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m4)
anova(m1, m4)
AIC(m1, m4)
# It seems that including the squared term for the number of channels significantly improves the results
# Let's include logging the epochs
m5 <- lm(log.score ~ num.channels * lr * epochs * dropout * I(num.channels ^ 2) + lin.fin + log(epochs), data=d)
summary(m5)
anova(m4, m5)
AIC(m4, m5)
# Worked really well! Let's now try with interaction.
m6 <- lm(log.score ~ num.channels * lr * epochs * dropout * I(num.channels ^ 2) * log(epochs) + lin.fin, data=d)
summary(m6)
anova(m5, m6)
AIC(m5, m6)
# Minor improvement, now lets try stripping the model down.
m7 <- lm(log.score ~ num.channels * lr * log(epochs) * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m7)
anova(m6, m7)
AIC(m6, m7)
# Removing the standard epochs term seems to be have improved the AIC, what about removing num.channels
m8 <- lm(log.score ~ lr * log(epochs) * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m8)
anova(m7, m8)
AIC(m7, m8)
# Seems like the standard num.channels term is required.

# Lets now try scaling some of the terms to see if we get a better results
# The epochs are all in units of 10,000 epochs so lets try dividing by 10,000
m9 <- lm(log.score ~ lr * num.channels * I(epochs/1e4) * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m9)
anova(m7, m9)
AIC(m7, m9)
# It seems the log term is preferred, lets just out of curiosity try introducing the scaling term into the
# log function
m10 <- lm(log.score ~ lr * num.channels * log(I(epochs/1e4)) * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m10)
anova(m7, m10)
AIC(m7, m10)
# It seems like the scaling term has no effect so lets leave it out

# What about replacing the number of channels with the log of the number of channels
m11 <- lm(log.score ~ lr * log(num.channels) * log(epochs) * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m11)
anova(m7, m11)
AIC(m7, m11)
# Taking the log of the number of channels doesn't seem to help
# What about the log of both instances of num.channels
m12 <- lm(log.score ~ lr * log(num.channels) * log(epochs) * dropout * log(I(num.channels ^ 2)) + lin.fin, data=d)
summary(m12)
anova(m7, m12)
AIC(m7, m12)
# Also doesn't have much of an effect, can we use it to remove the num.channels^2 term though?
m13 <- lm(log.score ~ lr * log(num.channels) * log(epochs) * dropout + lin.fin, data=d)
summary(m13)
anova(m7, m13)
AIC(m7, m13)
# Nope, still need that squared term.

# Would taking the log of the learning rate help? We are after all only interested in the exponent
m14 <- lm(log.score ~ num.channels * log(lr) * log(epochs) * dropout * I(num.channels ^ 2) + lin.fin, data=d)
summary(m14)
anova(m7, m14)
AIC(m7, m14)
# Doesn't make any difference at all, hence let's stick with the un-logged as that's more intuitive.

# Let's explore the m7 model:
m <- m7
par(mfrow=c(2,2))
plot(m)
summary(m)
# From out model there is a lot of uncertainty (as expected with an R-squared value of 0.63)
# Some coefficients are significant though
# Dropout has a very complex relationship but a statistically significant one.
#   - Visualisation suggests that a lower dropout rate is better. 
# lin.fin = -4.132e-1 *** :
#   - Suggests that a increasing lin.fin improves CV score.
# As this is quite a complicated statistical model, let's visually explore some results
# The model does seem to display a very minor case of heteroscedasticity but hopefully nothing significant
# The model does have non-normal residuals on the tails but the Q-Q plot looks fine.

### Visualisation ###
epochs.max <- 90000
### Dropout and num.channels

# Getting model predictions
d.pred <- expand.grid(
  num.channels = unique(d$num.channels),
  lr = 1e-6,
  epochs = epochs.max,
  dropout = unique(d$dropout),
  lin.fin = 1
) 
d.pred$log.score <- predict(m, d.pred)
d.pred$cv.score <- exp(d.pred$log.score)

# Plots results
ggplot(data=subset(d, epochs == epochs.max & cv.score < 1), aes(x=num.channels, y=cv.score, col=factor(dropout)))+
  geom_point(aes(group=dropout))+
  geom_line(data=d.pred, aes(x=num.channels, y=cv.score, col=factor(dropout), group=dropout), linetype='dotdash')+
  labs(
    x = 'Total number of channels',
    y = 'CV Score',
    title = glue('Model performance at {epochs.max} epochs with lr = 1e-6 and lin.fin = 1'),
    col = 'Dropout'
  )

### Learning rate and number of channels
d.pred <- expand.grid(
  num.channels = unique(d$num.channels),
  lr = unique(d$lr),
  epochs = epochs.max,
  dropout = 0,
  lin.fin = 1
) 
d.pred$log.score <- predict(m, d.pred)
d.pred$cv.score <- exp(d.pred$log.score)

# Plots results
ggplot(data=subset(d, epochs == epochs.max & cv.score < 1), aes(x=num.channels, y=cv.score, col=factor(lr)))+
  geom_point(aes(group=dropout))+
  geom_line(data=d.pred, aes(x=num.channels, y=cv.score, col=factor(lr), group=lr), linetype='dotdash')+
  labs(
    x = 'Total number of channels',
    y = 'CV Score',
    title = glue('Model performance at {epochs.max} epochs with dropout = 0 and lin.fin = 1'),
    col = 'Learning Rate'
  )

### Epochs and final linear layer size 
d.pred <- expand.grid(
  num.channels = unique(d$num.channels),
  lr = 1e-6,
  epochs = epochs.max,
  dropout = 0,
  lin.fin = unique(d$lin.fin)
) 
d.pred$log.score <- predict(m, d.pred)
d.pred$cv.score <- exp(d.pred$log.score)

# Plots results
ggplot(data=subset(d, epochs == epochs.max & cv.score < 1), aes(x=num.channels, y=cv.score, col=factor(lin.fin)))+
  geom_point(aes(group=dropout))+
  geom_line(data=d.pred, aes(x=num.channels, y=cv.score, col=factor(lin.fin), group=lin.fin), linetype='dotdash')+
  labs(
    x = 'Total number of channels',
    y = 'CV Score',
    title = glue('Model performance at {epochs.max} epochs with dropout = 0 and lr = 1e-6'),
    col = 'Final linear layer size'
  )

### Epochs and number of channels
d.pred <- expand.grid(
  num.channels = unique(d$num.channels),
  lr = 1e-6,
  epochs = unique(d$epochs),
  dropout = 0,
  lin.fin = 2
) 
d.pred$log.score <- predict(m, d.pred)
d.pred$cv.score <- exp(d.pred$log.score)

# Plots results
ggplot(data=subset(d, cv.score < 1), aes(x=epochs, y=cv.score, col=factor(num.channels)))+
  geom_point(aes(group=num.channels))+
  geom_line(data=d.pred, aes(x=epochs, y=cv.score, col=factor(num.channels), group=num.channels), linetype='dotdash')+
  labs(
    x = 'Epochs',
    y = 'CV Score',
    title = 'Model performance with dropout = 0, lin.fin = 2 and lr = 1e-6',
    col = 'Total number of channels'
  )
# The results of the final fit seem to suggest that the larger models do best although it is very
# evident that more data is needed.
# It's also worth considering smaller learning rates too as these are likely to do best at larger epochs.
#   - TODO: Try increasing lin.fin (seq(3, 6, 1) etc) and include a quadratic lin.fin term
#   - TODO: Try small dropouts seq(1e-2, 9e-2, 1e-2) etc and include a quadratic dropout term
#   - TODO: Try smaller learning rates (maybe add that train from similar function to continue on from
#             similar neural networks)
#   - TODO: Try training networks with more blocks.
#   - TODO: Try training networks with more channels.

dbDisconnect(con)