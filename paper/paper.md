# What a back-to-back costs an NBA team

Schedule, travel and injuries over nine seasons, and what they add to a forecast

## Abstract

**Background.** Most people who work around an NBA team have a view on the schedule. What it costs on the scoreboard, and what it does to injuries, is argued about much more often than it is measured.

**Methods.** I used 9,754 games from October 2018 to December 2026 to estimate the cost of rest, congestion and travel in points, with opponent, team strength and home court held equal. A model with 45 inputs then forecast 8,229 games, each season from earlier seasons only. A third analysis followed 149,481 player-games for new injuries of more than seven days.

**Results.** Playing the night after a game cost 2.5 points (95% CI 1.9 to 3.0), and 1.8 (1.2 to 2.4) once absences, form and workload were also held equal. Tired teams shot worse and defended worse. I found no clear cost of travel. The model picked 65% of winners (AUC 0.70), and nearly all of that came from how good the teams were and who was out. In a simple model 26 schedule variables added nothing, while a single question, which team is on a back-to-back, did help. Long injuries were about as common on back-to-backs as on other nights (odds ratio 1.01, 0.90 to 1.13). A short absence in the previous four weeks was a much clearer warning (1.73, 1.57 to 1.91).

**Conclusion.** The schedule matters on the quarter of nights when only one team is tired. Over a season very little of it is left. I would use it to plan a night, but not to explain a season.

## 1. Introduction

An NBA team plays 82 games in about 25 weeks. Some come the night after the last one, some after a flight across the country, and the two teams on the floor have rarely had the same week (Figure 1). Coaches bring it up after a bad loss and performance staff build their plans around it.

Describing a schedule is the easy part. You can count rest days, flights and time zones, and you can score how dense a stretch of games is. A density score can tell you that Tuesday is hard. It cannot tell you how many points Tuesday costs, or whether the cost is large enough to change anything you do.

[[1]]

There are really several questions here, and they do not answer each other. An effect can be real and still be useless in a forecast, because the forecast already contains it or because someone fed it to the model badly. It can also cost points and have nothing to do with injuries. I could not find a study that followed the same games through all of this, so I asked three questions of the same nine seasons:

1. How many points does a tired night cost, and where do they go?
2. Does knowing the schedule make a forecast better?
3. Do tired nights hurt more players?

## 2. What we already know

### Rest

The best place to start is still a paper from 1997. Across 8,495 games, [Steenland and Deddens](https://pubmed.ncbi.nlm.nih.gov/9381060/) found that more than a day between games was worth 1.1 points to the home team and 1.6 to the visitor. A decade later [Entine and Small (2008)](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Nba.pdf) put the cost of no rest at 1.8 points against three days or more, and [Manner (2016)](https://doi.org/10.1515/jqas-2015-0088) estimated 1.9 for back-to-backs over eight seasons. The methods and the players were different, and the answers sit within a point of each other.

More recent work agrees on the direction ([Esteves et al., 2021](https://doi.org/10.1080/17461391.2020.1736179); [Pinzone et al., 2026](https://doi.org/10.1519/JSC.0000000000005365)), and the schedule itself has become fairer over time ([Bowman et al., 2023](https://doi.org/10.3233/JSA-220629)). Not everyone is convinced. A preprint that looked at the schedule, at tracking data and at one star's load management concluded that fatigue has a minimal effect on results ([Stephen et al., 2021](https://arxiv.org/abs/2112.14649)).

### Travel

Travel is messier. Visitors who fly west do worse in evening games ([Roy and Forest, 2018](https://doi.org/10.1111/jsr.12565)), and teams on back-to-backs win more often going east than west ([Charest et al., 2021](https://doi.org/10.5664/jcsm.9446)). However, home teams just back from the east have been found to lose 1.3 points while visitors lose nothing ([Leota et al., 2022](https://doi.org/10.3389/fphys.2022.892681)). [Cook et al. (2022)](https://doi.org/10.1080/07420528.2022.2113093) looked at 9,840 games and found that both distance and body clock hurt, distance probably more. And when the league finished the 2019-20 season on one site in Florida, with nobody travelling, the usual gap between home and away became smaller ([McHill and Chinoy, 2020](https://doi.org/10.1038/s41598-020-78901-2)).

All of these studies read travel off the schedule, and so do I. None of us knows when the plane left.

### Injuries

Here the literature is split. In three seasons of data, each extra day of rest went with 16% lower odds of injury ([Lewis, 2018](https://doi.org/10.4085/1062-6050-243-17)). Over the same three seasons, another group found that back-to-backs alone did not raise the rate of game injuries, although playing away did ([Teramoto et al., 2017](https://doi.org/10.1016/j.jsams.2016.08.020)). The condensed 2020-21 season had 42% more injuries than the seasons from 2015 to 2018 ([Morikawa et al., 2022](https://doi.org/10.1177/23259671221121116)). The best data belong to the league, and with medical records from nine seasons [Herzog et al. (2026)](https://doi.org/10.1007/s40279-026-02457-w) found no lower injury risk in players who had been rested.

### Forecasting games

Published models usually pick between 66% and 72% of NBA winners ([Manner, 2016](https://doi.org/10.1515/jqas-2015-0088); [Zhao et al., 2023](https://doi.org/10.3390/e25050765); [Walsh and Joshi, 2024](https://doi.org/10.1016/j.mlwa.2024.100539)). These numbers are hard to compare, because the seasons and the inputs are different, and because some models use statistics that only exist once the game is under way ([Ouyang et al., 2024](https://doi.org/10.1371/journal.pone.0307478)). It is also not clear how much the method matters. Outside sport, a review of 71 studies found no advantage for machine learning over logistic regression in clinical prediction ([Christodoulou et al., 2019](https://doi.org/10.1016/j.jclinepi.2019.02.004)).

## 3. Data

### 3.1 Sources

All the data are public (Table 1). The schedule and the injury reports come from [airball](https://github.com/josedv82/airball), an open R package, and its [API](https://github.com/josedv82/airball_api).

**Table 1. Data sources**

| Source | What I took from it | Period | Known weakness |
| --- | --- | --- | --- |
| Schedule and results, from airball 2.0 and hoopR | Date, arena and score, and from those rest, trips, time zones and altitude | October 2018 to 23 December 2026 | Travel is a straight line between arenas |
| Player box scores, same source | Minutes and shooting, who played and who did not | Same | Missing for 36 play-in games |
| Official NBA injury reports | Who was still listed as out in the last version for each game, and the reason given | From 17 December 2018 | Reasons are not diagnoses, and some absences are never listed |
| Birth dates, from Basketball-Reference | Age | Same | A few players could not be matched |

### 3.2 Games

There are 10,684 games in the file, including 672 playoff games. Each question uses a slightly different part of it (Figure 2). To estimate the cost in points I left out the playoffs, where both teams have the same rest, the games at neutral venues, and the games in which the home team was playing for the first time that season and had no previous game to rest from. The two seasons disrupted by COVID-19 stayed in the main analysis and came out in a check.

[[2]]

### 3.3 Schedule situations

Each team in each game was given one label, counted in calendar days from its own previous game (Table 2). When I write *tired* I mean the second night of a back-to-back. It is a label for the schedule and says nothing about how anyone felt.

**Table 2. Rest before the game, 9,754 games**

| Situation | Definition | Home teams | Visitors |
| --- | --- | --- | --- |
| Back-to-back, third in four | Played yesterday, and it is the third game in four days | 1,113 (11%) | 1,407 (14%) |
| Other back-to-back | Played yesterday | 418 (4%) | 489 (5%) |
| Third in four, rested | One day off, third game in four days | 1,347 (14%) | 1,225 (13%) |
| One day off | The reference: every cost is measured against this one | 4,854 (50%) | 4,911 (50%) |
| Two days off or more | Split into two, three, and four or more in the analysis | 2,022 (21%) | 1,722 (18%) |

Exactly one team was on a back-to-back in 25% of games, and both were in 5%. A team had travelled if its last game was in another city. Time zones were counted from the previous arena, one to three, east or west.

### 3.4 Injuries

Teams keep changing the injury report during the day, and a player who is questionable in the morning often plays at night. I used the last version for each game, so here *out* means out. The report gives a reason for each absence, and it has holes. I therefore counted something that is hard to miss: a regular who played, missed his team's next game with a new injury listed, and did not play again for more than seven days. Illness, rest and load management did not count. This gives 2,594 *long injuries* in 149,481 player-games, about 12 per team in a season.

The seven days matter more than they seem to. After the first night of a back-to-back the next game is tomorrow, so a small knock costs a game that two days off would have hidden. Counting any missed game would make back-to-backs look dangerous for the wrong reason.

## 4. The model

The model estimates how likely the home team is to win, using only what was known before tip-off.

### 4.1 Inputs

There are 45 inputs, in three groups and with two that mix them (Table 3). Betting odds are not included, and neither is anything that happened during the game.

**Table 3. What the model knows before tip-off**

| Group | Inputs | What they are |
| --- | --- | --- |
| Strength | 12 | Elo of both teams, win share, point difference per game, streak, last ten games |
| Who is out | 5 | Usual minutes of the players listed as out and how many they are, for each team |
| Schedule | 26 | Rest days, back-to-backs, third game in four days, fourth in six, games in the last 7 and 14 days, trip distance, time zones, altitude |
| Schedule and strength mixed | 2 | Rest advantage multiplied by the gap in strength |

Elo is a running score of how good a team is ([Hvattum and Arntzen, 2010](https://doi.org/10.1016/j.ijforecast.2009.10.002)). Every team started at 1,500 in October 2018. Before each game, the gap between the two ratings, plus 40 for playing at home, gives the result the home team should expect, E. After it, both ratings move by up to 10 points, and by more when the result was a surprise:

```latex
E_h = \frac{1}{1 + 10^{-(R_h + 40 - R_a)/400}}, \qquad R_h \leftarrow R_h + 10\,(W_h - E_h)
```

Here R is the rating of the home team (h) or the visitor (a), and W is 1 for a home win and 0 for a loss. In these seasons 100 points of Elo were worth 4.2 points on the scoreboard.

### 4.2 How it learns

The model is XGBoost ([Chen and Guestrin, 2016](https://arxiv.org/abs/1603.02754)), which here means 500 very small decision trees added together. Each tree asks at most two questions in a row and ends in one of four answers, and each answer moves the chance up or down by a fraction of a point. The first tree looks for the questions that best separate home wins from home losses. The second tree does the same with whatever the first one got wrong, and so on until there are 500. Every answer is shrunk to 3% of its size before it is added, so that no single tree matters much.

Figure 3 follows one game from start to finish. I took the last day in the data and, among the games with one tired team, the one between the two closest records. Atlanta (17 wins and 11 losses) were at home after two days off. Detroit (17 and 12) had played the night before.

[[3]]

The model starts at 56%, which is how often home teams won in the games it learned from. The early trees care about strength and about who is out. Detroit had the better point difference, and the players Atlanta were missing usually play 51 more minutes a game than the ones Detroit were missing, so Atlanta drop to 44%. Rest explains less, so it takes about a hundred trees to show up, and then it brings Atlanta back to 52%. Without the schedule the model would have made Detroit the favourite. Atlanta won by 27, which proves nothing about the model either way.

### 4.3 Reading a forecast

The arrows in Figure 3c are SHAP values ([Lundberg et al., 2020](https://doi.org/10.1038/s42256-019-0138-9)), which split a forecast into the contribution of each input. They are useful when you have to explain one prediction to a coach, but they are easy to over-read. When two inputs say nearly the same thing, as rest days and back-to-backs do, the credit is shared between them in a way that means very little. They also explain the model and not the game.

### 4.4 Settings and comparison model

The settings (500 trees, two questions deep, a learning rate of 0.03) and the Elo constants had been chosen on the 2024-25 season, and I did not tune them again. Table A2 shows what other settings would have done. As a comparison I fitted a logistic regression on the same 45 inputs. A few inputs do not exist for a team's first game of a season. The trees handle those gaps on their own, and in the logistic regression they were filled with the median.

## 5. Methods

### 5.1 Cost in points

The final margin of game g, home team h against visitor a in season s, was modelled as

```latex
m_g = \alpha + \theta_{h,s} - \theta_{a,s} + \sum_k \beta_k \left( x_{k,h} - x_{k,a} \right) + \varepsilon_g
```

where α is home advantage and θ is how good a team was that season. Each x is 1 if the team was in schedule situation k and 0 if not, so β is what that situation is worth in points against a team with one day off and no trip. The model was fitted by least squares.

This compares each team with itself over a season. It does not deal with everything else that changes on a tired night, when players sit out, the team may be in a bad run and the week has often been long. A second version therefore holds all of that equal as well (Table 4).

**Table 4. What the second version holds equal, always as home minus visitor**

| What could mislead | How it was measured |
| --- | --- |
| Strength on the day | Elo before the game, on top of season strength |
| Form and momentum | Average margin so far, streak, last ten games |
| Injuries | Usual minutes of the players listed as out |
| Players rested without being listed | Every regular who did not play, weighted by his average game score |
| Workload | Games in the last 7 and 14 days |
| Travel | Distance, time zones, change in altitude |

### 5.2 Where the points go

Using the 9,718 games with a box score, I split each game into two attacks and modelled points per 100 possessions, and the statistics behind them, in the same way. Each team had one strength in attack and one in defence per season, and standard errors were clustered by game.

### 5.3 Testing the forecasts

Every season from 2020-21 on was forecast by a model that had only seen earlier seasons, 8,229 games in all. I report four measures. *Accuracy* is the share of winners picked. *AUC* is the chance that the model ranks a home win above a home loss, where 0.50 is a coin toss. *Log loss* and the *Brier score* judge the percentages themselves, and log loss is hard on confident mistakes. *Calibration* asks whether games given a 70% chance are won 70% of the time. Log loss was the main measure, because it rewards honest percentages ([Gneiting and Raftery, 2007](https://doi.org/10.1198/016214506000001437)). Intervals came from resampling whole weeks.

To see what the schedule adds, I compared the full model with one that had no schedule inputs. I then repeated the exercise with a plain logistic regression on four measures of strength, which received either all 26 schedule variables or a single one: whether only one team is on a back-to-back, and which. This second test used the 7,589 forecast games that are also in the points analysis.

### 5.4 Case studies

Both teams were picked by a rule, so that I could not fall for a good story. The first is the team whose back-to-backs cost it the most points over one season. The second is the team whose own cost is furthest from the league's.

### 5.5 Injuries

Rates are for regulars, players who average 15 minutes or more. I compared the odds of a long injury after each kind of rest with logistic regression, holding usual minutes, injury history, venue, travel and point of the season equal, with standard errors clustered by player. I also built risk groups from four facts known before a game, for each season from 2021-22 on, using only the seasons before it. Short absences, workload and age were tested from each team's 13th game on, so that every player had four weeks of games behind him.

## 6. Results

### 6.1 A tired night costs two to three points

Teams on a back-to-back did 2.5 points worse than the same teams would have done with a day off (95% CI 1.9 to 3.0). About three in four back-to-backs are also the third game in four days, and those cost 2.7 points (2.0 to 3.3) against 1.9 (1.0 to 2.9) for the others (Figure 4). More rest than one day did not help more. Two, three and four days off all looked like one.

[[4]]

For two equal teams, the home side wins about 56% of the time. On the harder kind of back-to-back that falls to 49% (46 to 51), so home court is gone. When the visitor is the tired one it rises to 63% (61 to 65). In the 470 games in which both teams were tired the two costs cancelled out.

Some of this is players who were never going to play. With absences, form, workload and travel held equal as well, the cost of a back-to-back dropped to 1.8 points (1.2 to 2.4). I read 2.5 as what the night costs the team, and 1.8 as closer to what it costs the players who do play.

The result was stable. I asked the same question in eight other ways and the answer stayed between 1.9 and 2.7 (Table A1), and the cost was there in all nine seasons, although a single season is too noisy to say much. Older studies had a similar number (Figure 5). Over the same period home advantage went from about six points to 1.8.

[[5]]

### 6.2 The points go at both ends of the floor

Tired teams scored 1.1 points fewer per 100 possessions (95% CI 0.7 to 1.5) and gave up 1.3 more (0.9 to 1.7). Almost all of it was shooting (Figure 6). They made fewer of their shots, inside and from three, and their opponents made more. Turnovers, free throws and the share of threes did not change clearly, and games were slower by about a quarter of a possession. Holding absences equal took about a quarter off the first number and a fifth off the second, and left the pattern as it was.

[[6]]

The defensive half is easy to miss on the night, because it looks as if the other team is having a good evening. A late closeout is an obvious candidate, but I cannot test that with a box score.

I also checked what had happened the night before. When that game had gone to overtime, the back-to-back cost another 2.3 points (0.2 to 4.4). There were only 179 of those, and it was one of five things I tried. The other four (a close game, a blowout, a trip in between, the minutes of the best players) showed nothing clear, so I would treat the overtime result as a lead and no more.

### 6.3 I could not find a clear cost of travel

People who live this schedule may not like this result. Taken together, the seven travel and time-zone terms could have come from chance (p = 0.18). One did stand out, a trip one time zone east, which cost 0.9 points with an interval above zero. But two zones looked cheaper than one and distance added nothing clear, and with seven terms in a model one of them will often look interesting.

I am not saying that flying is free. Nine seasons of final scores cannot see the price. Sleep and soreness might, and I have neither.

### 6.4 The model picks about two winners in three

Over seven seasons the model picked 65% of winners, with an AUC of 0.70 (Table 5). How good it looks depends on the year. The AUC was 0.65 in 2022-23 and 0.74 in 2025-26 (Figure 7).

**Table 5. Performance on 8,229 games, 2020-21 to 23 December 2026.** Lower is better for log loss and Brier. In brackets: 95% intervals.

| Forecast | Accuracy | AUC | Log loss | Brier |
| --- | --- | --- | --- | --- |
| Always the home team | 55% | 0.50 | 0.688 | 0.248 |
| The better record | 63% | | | |
| The higher Elo | 63% | | | |
| XGBoost, 45 inputs | 65% (64 to 66) | 0.698 (0.684 to 0.712) | 0.626 (0.616 to 0.636) | 0.218 |
| Logistic regression, same inputs | 66% (65 to 67) | 0.705 (0.690 to 0.719) | 0.622 (0.611 to 0.633) | 0.216 |

Two rows of that table deserve a second look. Picking the team with the higher Elo already gets 63% right, so the rest of the machinery buys two more winners in a hundred. And the logistic regression did as well as the trees, or slightly better. The two made the same pick in 91% of games.

[[7]]

What the model does well is say how sure it is. Games it gave about 70% were won 69% of the time (Figure 8). It was a little too confident at the top, with a calibration slope of 0.92 (95% CI 0.86 to 0.98), and weaker in the playoffs, where the AUC was 0.64 over 507 games. That is probably what happens when the bad teams have gone home.

[[8]]

### 6.5 Strength does most of the work, and one question does the rest

Taking away what the strength inputs contribute moves a forecast by 14 points on average (Figure 9). For the injury list it is 5 points. For the whole schedule, 28 inputs that take up a third of all the questions the trees ask, it is 2.

[[9]]

Giving the schedule to the trees made no difference I could be sure of. Log loss fell by 0.001, and the 95% interval runs from 0.002 worse to 0.003 better. In the logistic regression it did not fall at all.

I then tried it the other way round, starting from a plain model of strength. All 26 schedule variables together did not improve it. A single one did, whether only one team is on a back-to-back (0.0024, 95% CI 0.0011 to 0.0038), and it helped in six of seven seasons. The exception was 2025-26.

[[10]]

The top half of Figure 10 shows why. When only the home team was tired, a forecast without the schedule gave it 56%, about what it gives any home team, and those teams won 48% of 876 games. In the other three quarters of the season, with both teams rested or both tired, there was nothing to correct. Most of the other variables turned out to be noise on top of the one that counts.

### 6.6 San Antonio: a bad schedule does not explain a bad season

The San Antonio team of 2022-23 had the least favourable back-to-backs of any team in eight seasons (Figure 11). In 12 games only they were tired and in 6 only their opponent was. The Lakers had the kindest draw that year, 8 and 14.

San Antonio won two of those 12 games: the first, in Philadelphia, and the last, in Dallas on the final day, against a team that had left out its main players. In between they lost ten, by 21 points on average. You can see how a story gets written.

[[11]]

Taken apart, the story is less dramatic. Only two of the 12 games were at home and the opponents were better, which accounts for about half of the drop. The back-to-back took the two points it usually takes. Form, injuries and travel hardly differed. What is left, one point a game, is well within luck for 12 games.

Over the whole season back-to-backs took about 17 points from the Spurs and gave 15 to the Lakers. The two teams finished 835 points apart. With everything held equal, the schedule accounts for 23 to 33 of them, which is one win at the most.

### 6.7 Brooklyn: a team that looks as if it cannot play tired

If one team had its own problem with back-to-backs, it would be Brooklyn. From 2018-19 to 2025-26 they won 252 of 511 games when rested and 35 of 108 on a back-to-back. Losses by 20 or more went from 8% of games to 22%.

I tried to explain it away. With opponent, home court, Elo, form, injuries, absences, travel and workload all held equal, Brooklyn still lost 4.9 points more on a back-to-back than the usual cost (95% CI 2.1 to 7.6; Figure 12). The gap was there in all eight seasons, and dropping any one of them does not remove it (Table A3).

[[12]]

I still would not act on it. For a start, I went looking through 30 teams. If all 30 reacted alike, the most extreme one would sit about 3 points out by luck, and one as extreme as Brooklyn would turn up about 1% of the time, which is unlikely but not impossible when you go looking. Then there is Portland, who won more of their games on back-to-backs (55 of 111) than when rested (227 of 511). I doubt anyone is building a plan around that.

What settled it for me is the lower half of Figure 12. A team's record in the first four seasons said nothing about its record in the next four (r = −0.18, 95% CI −0.50 to 0.20). Brooklyn was poor in both halves, so maybe something is there, but 108 games is not enough to give one team its own number.

### 6.8 Long injuries were about as common on tired nights

Back-to-backs did not produce clearly more long injuries (Figure 13). With minutes, injury history, venue and travel held equal the odds were 1% higher, and the data allow anything from 10% lower to 13% higher. At the top of that range a team would have one extra long injury every three or four years.

[[13]]

Please do not read that as a clean bill of health. Teams already rest the players they worry about, so this is the risk for those who were cleared to play. Soreness that never reaches the list is not in here, and neither is anything that builds up over years.

The clearest warning was an ordinary one. Regulars who had missed up to a week with an injury, once, in the past four weeks had 26.9 long injuries per 1,000 player-games, against 15.5 for players with no such absence. After two or more it was 51.1, or one game in 20. With age, minutes, workload and history held equal the odds were 1.7 times as high (95% CI 1.57 to 1.91), and the gap was there in all nine seasons. In 38% of these cases the long injury was listed for the same part of the body, so the first problem had probably not gone away.

Weeks far above a player's four-week average came with no more long injuries than other weeks (odds ratio 0.91, 0.81 to 1.04). That is the idea behind the acute to chronic ratio. Total minutes did matter a little: two more hours on court over the four weeks went with 9% higher odds (95% CI 1% to 18%). Age made no clear difference to how many there were, although it changed the type of injury. Long muscle strains went from 1.3 per 1,000 up to age 23 to 3.7 over 32, a result that rests on 319 strains.

### 6.9 Risk can be ranked, but the player cannot be named

You often hear that nobody can predict injuries, but that you can stratify risk. Figure 14 is an attempt to show what that means.

Players were sorted into five equal groups with four facts known before the game: usual minutes, long injuries this season, long injuries last season, and how far into the season it was. The top group went on to have 28 long injuries per 1,000 player-games and the bottom group 12. Over a player's next ten games that is 22% against 11%, which is a difference I would want to know about.

[[14]]

Now look at the right-hand side and try to say where the next red dot goes. In the riskiest group 97 of 100 games still end without a long injury, and 69% of all long injuries happen to someone outside it (AUC 0.59). [Bahr (2016)](https://doi.org/10.1136/bjsports-2016-096256) made this argument about screening tests years ago, and nothing here gives me a reason to disagree.

## 7. Practical applications

Some of what follows comes straight from the numbers, and some of it is my judgement about what to do with them.

### Before a game

Find the games where only one side is on a back-to-back. In 2025-26 each team was the only tired one on 5 to 14 nights, so the list is short. Figure 15 gives a rough idea of what each of those nights is worth. Between two even teams it is about seven points of win chance, and it does not shrink much until one side is clearly better.

[[15]]

### By job

What to do with it depends on the job you have (Table 6).

**Table 6. What I would do with this**

| If you are | I would | Because |
| --- | --- | --- |
| A coach | Settle the rotation for the one-sided nights ahead of time, and look for ways to get easier shots and defend with less scrambling | Tired teams lose about one point per 100 possessions at each end, nearly all of it through shooting |
| Performance staff | Put recovery time and money into those nights. A monthly average hides them | One day off was enough to get the points back, and I saw nothing extra from two or three |
| Medical staff | Move a player who is back from a few days out near the top of the list for the next four weeks, and check the same body part first | 27 long injuries per 1,000 player-games against 15, and the same part in 38% of cases |
| An analyst | Start with strength and who is out, add the one question about rest, and test on several seasons | 26 variables added nothing that one did not |
| A general manager | Leave the schedule out of the end-of-season review | The unluckiest team in eight years lost about half a win to it |

### What I would not do

I would not bench a healthy player because of his risk score. Even if a night off removed all the risk, you would sit players from the top group for about 35 games to avoid one long injury. The groups are better for settling who gets treatment time first, or who rests when only one of two can. They are also good for planning a squad, because the total is far easier to call than the name: the model expected 1,821 long injuries from 2021-22 on and there were 1,912.

I would not build a travel policy on this paper either. The final score shows no clear cost, and that is a weak reason to book a worse flight.

### In an app

[NBA Schedule Density](https://josedv82.github.io/NBA-Game-Density-App/web/), an open app, shows these ideas on the current season. Its density score runs from 0 to 100 and says how hard a team's schedule is around each game. With its weights moved toward the costs in Figure 4, so that back-to-backs count for more and travel for less, the score followed results better, also in seasons it had not seen (Table A4). It still explains less than 1% of them, so I would not bet with it.

## 8. Discussion

The main finding is that the schedule costs points on the nights when one team is tired and the other is not. That is about a quarter of games. Over 82 of them, with each team getting its share of both kinds, very little is left. This may be why the argument never ends. A coach who says that a back-to-back cost him the game can be right about the game, and an analyst who says that the schedule does not matter can be right about the season.

The size of the cost fits what others found in the 1990s, the 2000s and the 2010s, and I do not know why it has moved so little. Teams play fewer back-to-backs than they did, [14.2 each this season](https://www.nba.com/news/2026-27-nba-schedule-notes-numbers-to-know) against 19.3 in 2014-15, but the ones that are left seem to cost the same. My guess is that better travel and bigger staffs have been cancelled out by a game that asks for more running. It is only a guess, and the older studies did not measure exactly the same thing.

The shooting result also has support. In 2016-17, shooting was among the things that best separated tired teams from rested ones ([Esteves et al., 2021](https://doi.org/10.1080/17461391.2020.1736179)). [Pinzone et al. (2026)](https://doi.org/10.1519/JSC.0000000000005365) saw the effect of relative rest in points allowed but not in points scored. I see it in both, with about four times as many games.

On travel I disagree with several careful papers, and I would not take my word over theirs. Most of them look at narrower situations, such as evening games, trips home, or the second night going east or west. I asked whether travel shows up on average once rest is accounted for, and it may be that both answers are right.

The forecasting part has a lesson about testing. On 2025-26 alone the model reaches an AUC of 0.74. Over seven seasons it is 0.70. One good season flatters it, and I would be careful with any model tested on a single year. That the simpler model did just as well fits what others have seen in medicine ([Christodoulou et al., 2019](https://doi.org/10.1016/j.jclinepi.2019.02.004)) and lately in the WNBA ([Zhang et al., 2026](https://doi.org/10.3389/fpubh.2026.1923078)).

On injuries, the short absences are what I would follow up. The league's own study points the same way. Rest on its own did not change the risk, but when one-game absences with an injury were counted in, players who had missed one or two games had a 40% higher risk of a longer injury (hazard ratio 1.40, 1.16 to 1.69; [Herzog et al., 2026](https://doi.org/10.1007/s40279-026-02457-w)). They worked from medical records and I worked from a public list, so it is encouraging that we arrive at a similar place. In Australian football too, the risk stays up for weeks after a player returns ([Stares et al., 2019](https://doi.org/10.1177/0363546519852622)), and a review of twelve studies found that an old injury can raise the risk of a different one ([Toohey et al., 2017](https://doi.org/10.1136/bjsports-2017-097500)). The case against the acute to chronic ratio has been made better elsewhere ([Impellizzeri et al., 2020](https://doi.org/10.1123/ijspp.2019-0864)).

### Limitations

The league does not hand out back-to-backs at random. Season-long strength handles much of that, but not all. I had also seen the numbers in Figure 4 before I tried the one-question forecast, although older studies had already pointed to it. And because the model settings were chosen on 2024-25, forecasts for the seasons before it are not fully blind. All the forecasts use the last injury report for each game, so anyone making them in the morning will know less.

The injury list is the weakest part. About 26% of long absences by regulars had no entry on it. Some were suspensions, trades or personal reasons and some are gaps, and a listed soreness can be caution as much as injury. I also found the short-absence signal in the same seasons I tested it on. A club with its own medical data should be able to do better than this, although I suspect it would still be ranking risk.

Minutes here are minutes in games. I cannot see practice, the gym, sleep or the flight, and play style, tracking data and betting odds are not in the analysis at all.

## 9. Conclusion

A back-to-back costs an NBA team two to three points, through its shooting and its defence, and that number has been about the same for as long as people have measured it. It is worth planning for on the ten or so nights a year when you are the only tired team on the floor. It adds a little to a forecast, if you ask one simple question. It does not explain a season, and I could not tie it to long injuries. For those I would look first at who has just missed a few days.

## Data, code and disclosures

The schedule, player and injury files are in the [airball API repository](https://github.com/josedv82/airball_api). The forecast model is in [NBA\_Schedule\_XGBoost\_Classifier](https://github.com/josedv82/NBA_Schedule_XGBoost_Classifier) and the density formula in [NBA-Game-Density-App](https://github.com/josedv82/NBA-Game-Density-App). The scripts and tables behind every number here are in the paper folder of the model repository. I used the TRIPOD+AI statement as a guide to what a paper should say about a forecast model ([Collins et al., 2024](https://doi.org/10.1136/bmj-2023-078378)). The analysis plan was not registered beforehand.

The data package, the model and the app described here are maintained by the author. All data are public and concern games, minutes and listed absences. The injury results are given for groups, never for a named player. Birth dates come from the public bball-reference-datasets repository, built from Basketball-Reference. The analysis and the draft were prepared with the help of Claude, an AI assistant from Anthropic. This paper has not been peer reviewed.

## References

1. Bahr R. Why screening tests to predict injury do not work, and probably never will: a critical review. *Br J Sports Med* 2016;50(13):776-780. [doi:10.1136/bjsports-2016-096256](https://doi.org/10.1136/bjsports-2016-096256)
2. Bowman RA, Harmon O, Ashman T. Schedule inequity in the National Basketball Association. *J Sports Anal* 2023;9(1):61-76. [doi:10.3233/JSA-220629](https://doi.org/10.3233/JSA-220629)
3. Charest J, Samuels CH, Bastien CH, Lawson D, Grandner MA. Impacts of travel distance and travel direction on back-to-back games in the National Basketball Association. *J Clin Sleep Med* 2021;17(11):2269-2274. [doi:10.5664/jcsm.9446](https://doi.org/10.5664/jcsm.9446)
4. Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. KDD 2016. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
5. Christodoulou E, Ma J, Collins GS, Steyerberg EW, Verbakel JY, Van Calster B. A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models. *J Clin Epidemiol* 2019;110:12-22. [doi:10.1016/j.jclinepi.2019.02.004](https://doi.org/10.1016/j.jclinepi.2019.02.004)
6. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. [doi:10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378)
7. Cook JD, Charest J, Walch O, Bender AM. Associations of circadian change, travel distance, and their interaction with basketball performance: a retrospective analysis of 2014-2018 National Basketball Association data. *Chronobiol Int* 2022;39(10):1399-1410. [doi:10.1080/07420528.2022.2113093](https://doi.org/10.1080/07420528.2022.2113093)
8. Entine OA, Small DS. The Role of Rest in the NBA Home-Court Advantage. *J Quant Anal Sports* 2008;4(2). [Full text](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Nba.pdf)
9. Esteves PT, Mikolajec K, Schelling X, Sampaio J. Basketball performance is affected by the schedule congestion: NBA back-to-backs under the microscope. *Eur J Sport Sci* 2021;21(1):26-35. [doi:10.1080/17461391.2020.1736179](https://doi.org/10.1080/17461391.2020.1736179)
10. Gneiting T, Raftery AE. Strictly Proper Scoring Rules, Prediction, and Estimation. *J Am Stat Assoc* 2007;102(477):359-378. [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
11. Herzog MM, Brink A, Gondalia R, DiFiori JP, Mack CD. The Relationship Between Games Missed for Rest or Load Management and Injury in the National Basketball Association, 2014-15 Through 2022-23. *Sports Med* 2026;56(9):2313-2323. [doi:10.1007/s40279-026-02457-w](https://doi.org/10.1007/s40279-026-02457-w)
12. Hvattum LM, Arntzen H. Using ELO ratings for match result prediction in association football. *Int J Forecast* 2010;26(3):460-470. [doi:10.1016/j.ijforecast.2009.10.002](https://doi.org/10.1016/j.ijforecast.2009.10.002)
13. Impellizzeri FM, Tenan MS, Kempton T, Novak A, Coutts AJ. Acute:Chronic Workload Ratio: Conceptual Issues and Fundamental Pitfalls. *Int J Sports Physiol Perform* 2020;15(6):907-913. [doi:10.1123/ijspp.2019-0864](https://doi.org/10.1123/ijspp.2019-0864)
14. Leota J, Hoffman D, Czeisler MÉ, Mascaro L, Drummond SPA, Anderson C, et al. Eastward Jet Lag is Associated with Impaired Performance and Game Outcome in the National Basketball Association. *Front Physiol* 2022;13:892681. [doi:10.3389/fphys.2022.892681](https://doi.org/10.3389/fphys.2022.892681)
15. Lewis M. It's a Hard-Knock Life: Game Load, Fatigue, and Injury Risk in the National Basketball Association. *J Athl Train* 2018;53(5):503-509. [doi:10.4085/1062-6050-243-17](https://doi.org/10.4085/1062-6050-243-17)
16. Lundberg SM, Erion G, Chen H, DeGrave A, Prutkin JM, Nair B, et al. From Local Explanations to Global Understanding with Explainable AI for Trees. *Nat Mach Intell* 2020;2(1):56-67. [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)
17. Manner H. Modeling and forecasting the outcomes of NBA basketball games. *J Quant Anal Sports* 2016;12(1):31-41. [doi:10.1515/jqas-2015-0088](https://doi.org/10.1515/jqas-2015-0088)
18. McHill AW, Chinoy ED. Utilizing the National Basketball Association's COVID-19 restart "bubble" to uncover the impact of travel and circadian disruption on athletic performance. *Sci Rep* 2020;10(1):21827. [doi:10.1038/s41598-020-78901-2](https://doi.org/10.1038/s41598-020-78901-2)
19. Morikawa LH, Tummala SV, Brinkman JC, Buckner Petty SA, Chhabra A. Effect of a Condensed NBA Season on Injury Risk: An Analysis of the 2020 Season and Player Safety. *Orthop J Sports Med* 2022;10(9):23259671221121116. [doi:10.1177/23259671221121116](https://doi.org/10.1177/23259671221121116)
20. Ouyang Y, Li X, Zhou W, Hong W, Zheng W, Qi F, et al. Integration of machine learning XGBoost and SHAP models for NBA game outcome prediction and quantitative analysis methodology. *PLoS One* 2024;19(7):e0307478. [doi:10.1371/journal.pone.0307478](https://doi.org/10.1371/journal.pone.0307478)
21. Pinzone AG, Gant RW, Magee MK, Barkley JE, Jajtner AR. Relative Rest Index Influences Team Performance and Game Outcomes in Recent NBA Competition. *J Strength Cond Res* 2026;40(5):585-590. [doi:10.1519/JSC.0000000000005365](https://doi.org/10.1519/JSC.0000000000005365)
22. Roy J, Forest G. Greater circadian disadvantage during evening games for the National Basketball Association (NBA), National Hockey League (NHL) and National Football League (NFL) teams travelling westward. *J Sleep Res* 2018;27(1):86-89. [doi:10.1111/jsr.12565](https://doi.org/10.1111/jsr.12565)
23. Stares JJ, Dawson B, Peeling P, Heasman J, Rogalski B, Fahey-Gilmour J, et al. Subsequent Injury Risk Is Elevated Above Baseline After Return to Play: A 5-Year Prospective Study in Elite Australian Football. *Am J Sports Med* 2019;47(9):2225-2231. [doi:10.1177/0363546519852622](https://doi.org/10.1177/0363546519852622)
24. Steenland K, Deddens JA. Effect of travel and rest on performance of professional basketball players. *Sleep* 1997;20(5):366-369. [PubMed 9381060](https://pubmed.ncbi.nlm.nih.gov/9381060/)
25. Stephen A, Yep M, Fain G. Tired of Misattribution, Modeling Player Fatigue in the NBA. Preprint, 2021. [arXiv:2112.14649](https://arxiv.org/abs/2112.14649)
26. Teramoto M, Cross CL, Cushman DM, Maak TG, Petron DJ, Willick SE. Game injuries in relation to game schedules in the National Basketball Association. *J Sci Med Sport* 2017;20(3):230-235. [doi:10.1016/j.jsams.2016.08.020](https://doi.org/10.1016/j.jsams.2016.08.020)
27. Toohey LA, Drew MK, Cook JL, Finch CF, Gaida JE. Is subsequent lower limb injury associated with previous injury? A systematic review and meta-analysis. *Br J Sports Med* 2017;51(23):1670-1678. [doi:10.1136/bjsports-2017-097500](https://doi.org/10.1136/bjsports-2017-097500)
28. Walsh C, Joshi A. Machine learning for sports betting: Should model selection be based on accuracy or calibration? *Mach Learn Appl* 2024;16:100539. [doi:10.1016/j.mlwa.2024.100539](https://doi.org/10.1016/j.mlwa.2024.100539)
29. Zhang Y, Du C, Fang Q. Dual-target modeling of team performance using regularized regression with expanding-window rolling validation and engineered feature ablation: methodological insights for small-sample digital public health analytics. *Front Public Health* 2026;14:1923078. [doi:10.3389/fpubh.2026.1923078](https://doi.org/10.3389/fpubh.2026.1923078)
30. Zhao K, Du C, Tan G. Enhancing Basketball Game Outcome Prediction through Fused Graph Convolutional Networks and Random Forest Algorithm. *Entropy* 2023;25(5):765. [doi:10.3390/e25050765](https://doi.org/10.3390/e25050765)

## Appendix: extra tables

**Table A1. The cost of a back-to-back, asked in other ways**

| Version | Points lost (95% CI) |
| --- | --- |
| Main model, both kinds of back-to-back together | 2.5 (1.9 to 3.0) |
| Everything in Table 4 held equal as well | 1.8 (1.2 to 2.4) |
| Elo before the game in place of season strength | 2.4 (1.8 to 3.0) |
| Without 2019-20 and 2020-21 | 2.6 (2.0 to 3.3) |
| Regular season only | 2.5 (1.9 to 3.0) |
| Margins cut off at 20 points, so blowouts count less | 1.9 (1.4 to 2.3) |
| First 41 games of the season | 2.7 (1.9 to 3.5) |
| Games 42 on | 2.4 (1.6 to 3.2) |
| Home team tired | 2.2 (1.4 to 3.0) |
| Visitor tired | 2.7 (1.9 to 3.4) |

**Table A2. Other settings for the trees.** Log loss on the same 8,229 games, lower is better. The settings I used are in bold. Half as many trees would have done slightly better, but I only know that now.

| Questions per tree | Trees | With the schedule | Without it |
| --- | --- | --- | --- |
| 1 | 500 | 0.623 | 0.624 |
| 2 | 250 | 0.623 | 0.624 |
| **2** | **500** | **0.626** | **0.627** |
| 2 | 1,000 | 0.633 | 0.635 |
| 3 | 250 | 0.626 | 0.626 |
| 3 | 500 | 0.632 | 0.633 |
| 4 | 250 | 0.628 | 0.631 |
| 4 | 500 | 0.637 | 0.643 |

**Table A3. Brooklyn's extra cost on back-to-backs as more is held equal.** Leaving out any one season keeps it between 4.4 and 5.8 points.

| Held equal | Extra points lost (95% CI) |
| --- | --- |
| Team strength, opponent, home court and trip | 5.0 (2.2 to 7.8) |
| Also Elo and average margin | 4.9 (2.2 to 7.7) |
| Also streak and last ten games | 4.9 (2.1 to 7.7) |
| Also workload, distance and altitude | 5.0 (2.2 to 7.8) |
| Also the injury list | 4.8 (2.1 to 7.6) |
| Also every regular who did not play | 4.9 (2.1 to 7.6) |
| All of it, with Elo and form in place of season strength | 4.8 (2.0 to 7.6) |

**Table A4. Density scores against the final margin.** The score adds six weights for each team and game: venue, rest category, days since the last game, whether the team travelled, time zones crossed and direction. The first weights were set by judgement. The new ones start there and move toward the costs in Figure 4, by an amount chosen by predicting each season from the other eight. The last row is the fair test, because those weights had not seen the later seasons.

| Weights | Points lost per 10 points of extra density | t value | t value, 2024-25 onward |
| --- | --- | --- | --- |
| Original, set by judgement | 0.37 (0.24 to 0.49) | 5.8 | 4.1 |
| Moved toward results, all seasons | 0.53 (0.42 to 0.64) | 9.2 | not independent |
| Moved toward results, 2018-19 to 2023-24 only | 0.62 (0.41 to 0.83) on later seasons | not tested | 5.8 |
