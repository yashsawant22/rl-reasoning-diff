# Crosscoder when-to-reason analysis (model-diff) — layer 12, TopK k=64

Borrowed checkpoint: `../rl-crosscoder/data/crosscoder_L12_topk64.pt`. Activations collected by model-diff (script 05).

Corpus: 33099 tokens (9684 reasoning / 23415 plain). Baseline reasoning fraction = **0.29**.

## Aggregate test (Claim 2): do RL-up-weighted features prefer reasoning tokens?

| feature group | n | mean rel-norm | mean reasoning-fraction | mean #fires |
|---|---|---|---|---|
| RLVR1-leaning | 40 | 0.506 | **0.82** | 289 |
| shared (mid) | 40 | 0.500 | **0.12** | 220 |
| DPO-leaning | 40 | 0.496 | **0.68** | 251 |
| most-RL-modified decile | 765 | 0.500 | **0.49** | 273 |
| least-modified decile | 765 | 0.500 | **0.25** | 251 |

**Verdict:** RLVR1-leaning reasoning-fraction = 0.82 vs baseline 0.29 → **SUPPORTS Claim 2.**

Decoder-split spread (rel-norm std over live features) = **0.0010** (≈0 ⇒ no discrete model-specific features; the DPO→RLVR1 difference is diffuse).

corr(RLVR1-lean, reasoning-fraction) = **+0.229** · corr(|modification|, reasoning-fraction) = **+0.251** (over 7652 live features).

## Most reasoning-selective features (shared dictionary is interpretable)

### feature 7562 — reasoning-fraction 1.00, rel-norm 0.500, fires on 59 tokens
- [R] ` A discounted shirt cost $6.75«,» a discounted pair`  (act 10.10)
- [R] ` they are given a discount. A discounted« shirt» cost $6`  (act 9.72)
- [R] ` shirt cost $6.75, a« discounted» pair of pants`  (act 9.57)
- [R] ` pair of pants cost $13.50«,» and discounted socks`  (act 9.02)
- [R] ` discounted shirt cost $6.75,« a» discounted pair of`  (act 8.68)

### feature 8032 — reasoning-fraction 1.00, rel-norm 0.504, fires on 92 tokens
- [R] `20 less, she would have $80«.» If Jolly`  (act 9.96)
- [R] `20 more, she would have $70«.» How much money`  (act 9.14)
- [R] ` cousin Rene, and Rene received $300«,» how much money`  (act 8.75)
- [R] `'s. If Niraj contributed $80«,» how much did`  (act 7.73)
- [R] ` $50 (which is the smaller share«),» how much did`  (act 7.49)

### feature 2335 — reasoning-fraction 1.00, rel-norm 0.500, fires on 69 tokens
- [R] `  What is the average amount of l«icks» it takes to`  (act 12.58)
- [R] ` is the average amount of licks it« takes» to get to`  (act 11.88)
- [R] ` the average amount of licks it takes« to» get to the`  (act 11.08)
- [R] ` average amount of licks it takes to« get» to the center`  (act 9.67)
- [R] ` Sam & David each take 70 l«icks» to get to`  (act 9.55)

### feature 6047 — reasoning-fraction 1.00, rel-norm 0.500, fires on 41 tokens
- [R] ` the hole.  What is the distance«,» in yards,`  (act 14.61)
- [R] ` the second store.  How much weight«,» in pounds,`  (act 13.40)
- [R] ` deducted for union dues. How much money«,» in dollars,`  (act 13.09)
- [R] ` the map. What is the actual distance«,» in miles,`  (act 12.16)
- [R] ` Max is 3, how much older«,» in dog years`  (act 11.59)

### feature 7781 — reasoning-fraction 1.00, rel-norm 0.499, fires on 104 tokens
- [R] ` 20 shares of a stock that costs« $»3 each.`  (act 10.81)
- [R] ` buys 20 shares of a stock that« costs» $3 each`  (act 9.04)
- [R] `Tom buys 20 shares of a stock« that» costs $3`  (act 8.24)
- [R] `20 shares of a stock that costs $«3» each. `  (act 7.38)
- [R] `Tom buys 20 shares of a« stock» that costs $`  (act 7.14)

### feature 6303 — reasoning-fraction 1.00, rel-norm 0.500, fires on 20 tokens
- [R] ` to be full? Let's think step« by» step.`  (act 0.07)
- [R] ` have in total? Let's think step« by» step.`  (act 0.07)
- [R] ` buy all those? Let's think step« by» step.`  (act 0.06)
- [R] ` the mural cost? Let's think step« by» step.`  (act 0.06)
- [R] ` make in total? Let's think step« by» step.`  (act 0.06)

### feature 388 — reasoning-fraction 1.00, rel-norm 0.498, fires on 28 tokens
- [R] `'s visit costs $250 but insurance will« cover» 80%`  (act 17.16)
- [R] ` costs $5 per pill, but insurance« covers» 80%`  (act 16.81)
- [R] ` pill, but insurance covers 80%« of» that cost.`  (act 12.75)
- [R] `250 but insurance will cover 80%« of» these medical bills`  (act 12.59)
- [R] ` medication costs $5 per pill, but« insurance» covers 80`  (act 11.44)

### feature 197 — reasoning-fraction 1.00, rel-norm 0.498, fires on 131 tokens
- [R] `A department store offers a 10%« discount» for the amount`  (act 15.33)
- [R] ` offering the entire set at 15%« off».  If`  (act 12.75)
- [R] ` when a certain website offers 30%« off» her entire purchase`  (act 12.49)
- [R] `.  The craft store was having a« sale» on small flags`  (act 12.21)
- [R] ` and is now sold at 20%« off». A box`  (act 12.15)

## Top RLVR1-leaning features (candidate when-to-reason taxonomy)

### feature 6884 — rel-norm 0.516, reasoning-fraction 0.99, fires on 312 tokens
- [R] ` How many shirts do they have in total«?» Let's think`  (act 5.11)
- [R] ` the total of college courses they both attended«?» Let's think`  (act 4.85)
- [R] ` tables did the carpenter make in total«?» Let's think`  (act 4.67)
- [R] ` did Fabian spent on his new accessories«?» Let's think`  (act 4.52)
- [R] ` the total number of books the two have«?» Let's think`  (act 4.49)

### feature 3301 — rel-norm 0.510, reasoning-fraction 0.97, fires on 301 tokens
- [R] ` the same amount of handmade crafts at Etsy«.» If both of`  (act 9.27)
- [R] `1/4 times more books than Betty«.» What's the`  (act 9.22)
- [R] ` earned 3 times this amount in August«.» In September,`  (act 8.69)
- [R] ` is now sold at 20% off«.» A box of`  (act 7.78)
- [R] ` 9 fewer green pens than pink pens«.» Tina has `  (act 7.72)

### feature 3977 — rel-norm 0.509, reasoning-fraction 0.47, fires on 281 tokens
- [P] `«On» 4 September`  (act 0.96)
- [P] `«On» March 26`  (act 0.96)
- [P] `«On» the last day`  (act 0.96)
- [P] `«On» October 7`  (act 0.96)
- [R] `«On» a road map`  (act 0.96)

### feature 5801 — rel-norm 0.508, reasoning-fraction 0.86, fires on 308 tokens
- [P] ` 1988 book brought probability and decision« theory» into AI .`  (act 7.58)
- [P] `1988 book brought probability and decision theory« into» AI . Among`  (act 5.87)
- [P] ` when you know very well we never even« touched» each other .`  (act 3.93)
- [R] ` many necklaces can he make? Let«'s» think step by`  (act 3.57)
- [P] ` networks , hidden Markov models , information« theory» , stochastic modeling`  (act 3.53)

### feature 3995 — rel-norm 0.508, reasoning-fraction 0.99, fires on 154 tokens
- [R] ` he pay a year for everything? Let«'s» think step by`  (act 10.19)
- [R] ` with her to buy all those? Let«'s» think step by`  (act 8.70)
- [R] ` Emily make after paying off expenses? Let«'s» think step by`  (act 8.44)
- [R] ` much will he have to pay? Let«'s» think step by`  (act 8.36)
- [R] ` spend on her coffee per week? Let«'s» think step by`  (act 8.08)

### feature 3185 — rel-norm 0.507, reasoning-fraction 0.81, fires on 811 tokens
- [R] `/4 of the remaining goes to livelihood« project» funds, and`  (act 7.79)
- [R] ` given to a restaurant. The rest was« sold» in 5`  (act 6.82)
- [R] `4 of the remaining goes to livelihood project« funds», and the`  (act 6.77)
- [R] ` and then low elevation push-ups, and« finally» floor push-ups`  (act 6.68)
- [R] ` yards beyond the hole.  On his« third» swing, he`  (act 6.26)

### feature 196 — rel-norm 0.507, reasoning-fraction 0.92, fires on 611 tokens
- [R] ` August. How much money did Diana earn« over» these three months`  (act 8.79)
- [R] ` in August. How much money did Diana« earn» over these three`  (act 8.63)
- [R] `.  How much money has she saved« over» 12 weeks`  (act 8.01)
- [R] `.  How many questions did Bob create« in» the three hours`  (act 6.94)
- [R] ` weeks.  How much money has she« saved» over 12`  (act 6.39)

### feature 5729 — rel-norm 0.507, reasoning-fraction 0.99, fires on 128 tokens
- [R] ` many oranges as apples she'll have today«.» How many fruits`  (act 7.80)
- [R] ` food-throwing time-outs for swearing«.» If each time`  (act 7.59)
- [R] ` that were sold than on the second day«.» If the flower`  (act 7.14)
- [R] ` a week for the next 4 weeks«.»  How much`  (act 6.97)
- [R] ` turn, she moves forward six more spaces«.» How many spaces`  (act 6.62)

### feature 3437 — rel-norm 0.507, reasoning-fraction 0.98, fires on 208 tokens
- [R] ` average? Let's think step by step«.»`  (act 7.05)
- [R] ` ones? Let's think step by step«.»`  (act 6.37)
- [R] ` share? Let's think step by step«.»`  (act 6.28)
- [R] ` total? Let's think step by step«.»`  (act 6.25)
- [R] ` price. Let's think step by step«.»`  (act 6.16)

### feature 7819 — rel-norm 0.506, reasoning-fraction 0.96, fires on 556 tokens
- [R] ` there were 75 items in the exam«?» Let's think`  (act 6.20)
- [R] ` junk mail will each of those houses get«?» Let's think`  (act 5.95)
- [R] ` trash cans are now in Veteran's Park«?» Let's think`  (act 5.70)
- [R] ` were sold on the 4th day«?» Let's think`  (act 5.46)
- [R] `32 tables. How many fish are there«?» Let's think`  (act 5.19)

### feature 362 — rel-norm 0.506, reasoning-fraction 0.94, fires on 369 tokens
- [R] ` He can do a triple equal to «90»% of the`  (act 6.29)
- [R] ` On the third day, they sold «10» less than twice`  (act 6.22)
- [R] `20 books, and her sister has «1»/4 times`  (act 6.21)
- [R] `4 more apples than last night, «10» times as many`  (act 5.99)
- [R] ` supermarket. Her friend Zahra received «1»/3 less`  (act 5.93)

### feature 1868 — rel-norm 0.506, reasoning-fraction 0.93, fires on 189 tokens
- [R] ` total? Let's think step by step«.»`  (act 8.03)
- [R] ` total? Let's think step by step«.»`  (act 7.70)
- [R] ` accessories? Let's think step by step«.»`  (act 7.57)
- [R] ` steps? Let's think step by step«.»`  (act 7.09)
- [R] ` towns? Let's think step by step«.»`  (act 7.04)
