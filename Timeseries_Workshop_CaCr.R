########################
# Timeseries Workshop
# May 20, 2026
# Code adapted by Anais Teyton
########################

########################
# Part 1
# Mock Data Creation
########################

set.seed(42)

dates <- seq(as.Date("2020-01-01"), as.Date("2025-12-31"), by = "day")
n <- length(dates)

# Day of year for seasonality
doy <- as.numeric(format(dates, "%j"))

# Temperature: seasonal curve (°C), colder in winter, warmer in summer
temp <- 10 + 15 * sin((doy - 80) * 2 * pi / 365) + rnorm(n, 0, 2)

# Ozone: correlated with temp (higher in summer/heat) + noise
ozone <- 20 + 1.5 * temp + rnorm(n, 0, 8)
ozone <- pmax(ozone, 0)  # no negative ozone

# Deaths: positively driven by both ozone and temp + baseline + noise
deaths <- round(80 + 0.15 * ozone + 0.3 * temp + rnorm(n, 0, 5))
deaths <- pmax(deaths, 0)

df <- data.frame(
  date  = dates,
  temp  = round(temp, 1),
  ozone = round(ozone, 1),
  death = deaths
)

envexp <- df %>% 
  select (-death)

outcome1 <- df %>% 
  select(-ozone, -temp)

outcome2 <- outcome1

outcome1 <- outcome1 |>
  uncount(death)

# Packages 
library(dplyr)
library(lubridate)
library(survival)
library(ggplot2)
library(tidyr)
library(splines)
library(gnm)
library(Epi)  

########################
# Part 2
# Descriptive assessment
########################

ggplot(df, aes(x=date, y=ozone)) +
  geom_line() + 
  xlab("")

ggplot(df, aes(x=date, y=death)) +
  geom_line() + 
  xlab("")

########################
# Approach 1: Traditional Conditional Logistic Regression
# Ref: https://github.com/benmarhnia-lab/acute_effects_workshop/tree/master
########################
envexp$wday<-wday(envexp$date)
envexp$week<-week(envexp$date)
envexp$month<-month(envexp$date)
envexp$year<-year(envexp$date)
envexp$day<-format(as.Date(envexp$date,format="%Y-%m-%d"), "%d")
envexp$date<- as.numeric(format(envexp$date, "%Y%m%d"))

outcome1$case_date<-outcome1$date
outcome1$year<-year(outcome1$date)
outcome1$month<-month(outcome1$date)
outcome1$wday<-wday(outcome1$case_date)
outcome1$ID_grp<-seq.int(nrow(outcome1)) 
outcome1$case_date <- as.numeric(format(outcome1$date, "%Y%m%d"))
outcome1 <- outcome1 %>% select(-date)  

df1 <- outcome1 %>%
  left_join(envexp, by = c("year", "month", "wday")) %>%
  mutate(case = if_else(case_date == date, 1, 0))

# many to many warning here is normal, as we are have many cases on the same day 
# AND we have several controls per case

# Quick check of exposure by case status:
df1 %>%
  group_by(case) %>%
  summarize(mean=mean(ozone))
# case  mean
# 1     0  35.8
# 2     1  35.9

model1<-clogit(case ~ ozone + temp + strata(ID_grp), data=df1)
summary(model1)
# Call:
#   coxph(formula = Surv(rep(1, 852339L), case) ~ ozone + temp + 
#           strata(ID_grp), data = df1, method = "exact")
# 
# n= 852339, number of events= 193576 
# 
# coef exp(coef)  se(coef)     z Pr(>|z|)    
# ozone 0.0015975 1.0015988 0.0003207 4.982 6.29e-07 ***
# temp  0.0039762 1.0039841 0.0010985 3.620 0.000295 ***
#   ---
#   Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
# 
# exp(coef) exp(-coef) lower .95 upper .95
# ozone     1.002     0.9984     1.001     1.002
# temp      1.004     0.9960     1.002     1.006
# 
# Concordance= 0.506  (se = 0.001 )
# Likelihood ratio test= 67.2  on 2 df,   p=3e-15
# Wald test            = 67.17  on 2 df,   p=3e-15
# Score (logrank) test = 67.18  on 2 df,   p=3e-15

########################
# Approach 2: Weighted Conditional Logistic Regression
# Ref: https://github.com/benmarhnia-lab/acute_effects_workshop/tree/master
########################

outcome2$case_date<-outcome2$date
outcome2$year<-year(outcome2$case_date)
outcome2$month<-month(outcome2$case_date)
outcome2$wday<-wday(outcome2$case_date)
outcome2$ID_grp<-seq.int(nrow(outcome2)) 

outcome2$case_date <- as.numeric(format(outcome2$date, "%Y%m%d"))
outcome2 <- outcome2 %>% select(-date)

df2 <- outcome2 %>%       
  left_join(envexp, by = c("year", "month", "wday")) %>%  #merge the exposure data
  mutate(case = if_else(case_date==date, 1, 0))            #generate case and control observations

model2<-clogit(case~ ozone + temp + strata(ID_grp), weights=death, method="approximate" , data=df2)
summary(model2)
# Call:
#   coxph(formula = Surv(rep(1, 9648L), case) ~ ozone + temp + strata(ID_grp), 
#         data = df2, weights = death, method = "breslow")
# 
# n= 9648, number of events= 2192 
# 
# coef exp(coef)  se(coef)     z Pr(>|z|)    
# ozone 0.0015975 1.0015988 0.0003207 4.982 6.29e-07 ***
# temp  0.0039762 1.0039841 0.0010985 3.620 0.000295 ***
#   ---
#   Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
# 
# exp(coef) exp(-coef) lower .95 upper .95
# ozone     1.002     0.9984     1.001     1.002
# temp      1.004     0.9960     1.002     1.006
# 
# Concordance= 0.511  (se = 0.01 )
# Likelihood ratio test= 67.2  on 2 df,   p=3e-15
# Wald test            = 67.17  on 2 df,   p=3e-15
# Score (logrank) test = 67.18  on 2 df,   p=3e-15

########################
# Approach 3: Conditional Quasi-Poisson Regression
# Ref: https://github.com/aureliotobias/casecrossover/tree/main
########################
df3<-df

df3$month<-month(df3$date)
df3$year <- year(df3$date)
df3$dow <- lubridate::wday(df3$date, week_start = 1)
df3$month <- as.factor(df3$month) 
df3$year  <- as.factor(df3$year) 
df3$dow   <- as.factor(df3$dow) 
df3$stratum <- with(df3, as.factor(year:month:dow)) 
df3$ind <- tapply(df3$death, df3$stratum, sum)[df3$stratum] 

# Fit fixed-effects conditional quasi-Poisson regression. 
model3 <- gnm(death ~ ozone + temp ,  
                data=df3, family=quasipoisson, subset=ind>0, eliminate=stratum) 

# Get Relative Risk for PM10. 
Epi::ci.exp(model3, subset="ozone")  
# exp(Est.)     2.5%    97.5%
# ozone  1.001599 1.001263 1.001934

# Quick comparison:
# Approach 1: 
#           coef     lci       uci
# ozone     1.002    1.001     1.002
# Approach 2: 
#           coef     lci       uci
# ozone     1.002    1.001     1.002
# Approach 3: 
#           coef     lci       uci
# ozone     1.001599 1.001263  1.001934
