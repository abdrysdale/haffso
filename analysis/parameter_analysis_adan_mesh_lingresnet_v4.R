# Which (hyper-) parameters have the biggest effect on model performance
# 19/01/2023
# by Alex Drysdale

# Imports libraries
library(fitdistrplus)
library(ggplot2)
library(cowplot)
library(glue)
library(DBI)
library(stringr)

# Clears environment variables
rm(list=ls())

table='adan56_mesh_lingresnet_v4'
con <- dbConnect(RSQLite::SQLite(),dbname=glue('../data/models/', table, '.sqlite3'))
d0 <- dbReadTable(con, table)
d0 <- d0[d0$file__model_saved == 1,] # Only saved models

# Converts channels to model mean number channels
channel.to.vec <- function(x){as.numeric(unlist(strsplit(gsub('[^[:alnum:] ]','', x), " ")))}
channel.sum <- function(x){sum(channel.to.vec(x))}
channel.mean <- function(x){mean(channel.to.vec(x))}
count.blocks <- function(x){str_count(x, "]") - 1}
channels.per.block <- function(x){channel.sum(x) / (channel.mean(x) * count.blocks(x))}
channels <- matrix(d0$model__layers__channels, ncol=1)

# Keeps only columns needed for analysis
d <- data.frame(matrix(ncol = 0, nrow = length(channels)))
d$num.channels <- apply(channels, 1, channel.sum)
d$mean.channels <- apply(channels, 1, channel.mean)
d$blocks <- apply(channels, 1, count.blocks)
d$chn.per.block <- apply(channels, 1, channels.per.block)
d$lin.fin <- d0$model__layers__lin_fin
d$dropout <- d0$model__dropout
d$epochs <- d0$train__epochs
d$weight.decay <- d0$train__optim_kwargs__weight_decay
d$lr <- d0$train__learning_rate
d$cv.score <- d0$train__cv_score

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

### Visualising correlations ###

ggplot(data=d, aes(x=num.channels, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=mean.channels, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=blocks, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=chn.per.block, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=lin.fin, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=dropout, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=weight.decay, y=log.score, col=epochs)) + geom_point()
ggplot(data=d, aes(x=lr, y=log.score, col=epochs)) + geom_point()

d$blocks <- factor(d$blocks)
min.log.cv <- min(d$log.score)
plot1 <- ggplot(data=subset(d, epochs==10000 & lin.fin==1), aes(x=mean.channels, y=log.score, col=chn.per.block,  size=blocks)) + 
  geom_point(alpha=.8) +
  geom_hline(yintercept=min.log.cv, lty=2, col='red') +
  theme(legend.position = 'none') +
  xlim(0, 100) + 
  ylim(-2.3, -1) + 
  labs(
    x="Channels Per Convolution",
    y="log(cross validation error)",
  )
plot2 <- ggplot(data=subset(d, epochs==10000 & lin.fin==2), aes(x=mean.channels, y=log.score, col=chn.per.block,  size=blocks)) + 
  geom_point(alpha=.8) +
  geom_hline(yintercept=min.log.cv, lty=2, col='red') +
  theme(legend.position = 'none') +
  xlim(0, 100) + 
  ylim(-2.3, -1) + 
  labs(
    x="Channels Per Convolution",
    y="log(cross validation error)",
  )
plot3 <- ggplot(data=subset(d, epochs==10000 & lin.fin==3), aes(x=mean.channels, y=log.score, col=chn.per.block,  size=blocks)) + 
  geom_point(alpha=.8) +
  geom_hline(yintercept=min.log.cv, lty=2, col='red') +
  theme(legend.position = 'right') +
  xlim(0, 100) + 
  ylim(-2.3, -1) + 
  labs(
    x="Channels Per Convolution",
    y="log(cross validation error)",
    col='Convolutional layers per block',
    size='Blocks',
  )

plot_grid(plot1, plot2, plot3, nrow=1, labels=c('LROS = 1', 'LROS = 2', 'LROS = 3'))

# Judging from this graph it seems like 60 channels per convolution seems the most optimum.
# Although, 90 channels per convolutional has the best result the general trend seems to be to peak at 60.
# It seems that a linear reduction output sie (LROS) of 3 seems the best performing.
# It's hard to tell if the number of blocks has any effect so we'll try 3 as this is the cheapest by far.
# Similarly with convolutional layers per block so we'll try 3 and 9.
# Thus the final network architecture will look like:
#   Channels per convolution:   [60, 120]
#   Convolutional blocks:       3
#   Conv. layers per block:     [5, 9]
#   Dropout:                    0
#   LROS:                       [3, 4]
#   Weight decay:               0.01
#   Learning rate:              0.001

dbDisconnect(con)
