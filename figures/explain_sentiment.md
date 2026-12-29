# sentiment, fold 0: 10 test rows at the 5th, 15th ... 95th percentile of the probe score

Score: P(Positive) (train-OOF one-vs-rest AUC 0.760). Probe fitted on train rows only, out-of-fold; test score = mean of the 5 fold models.
Test rows: 1000. Target: Sentiment.

- item  1 | score 0.254 | true No Sentiment | "Excited to tell y'all about the wonders of android today at #sxsw! See you soon."
- item  2 | score 0.403 | true No Sentiment | 'Finally got a new iPhone 4 so I can tweet from my phone again! Just in time for #SXSW Gah, this has been torture. #addictedtotheinterwebs'
- item  3 | score 0.477 | true No Sentiment | "RT @mention Check out this new #android app #bizzy, we're using it to check out #sxsw {link}"
- item  4 | score 0.547 | true No Sentiment | 'My first #SXSW blog post for the @mention Grand opening of the Apple popup store {link}'
- item  5 | score 0.592 | true No Sentiment | "Apple's pop-up store for #SXSW is just like what girl scouts do by planting themselves next to bank ATMS. CA\$H MONEY #thinmints"
- item  6 | score 0.630 | true Positive | 'Interesting debate on jcpenney tactics on site showing for irrelevant keywords on google/bing & punishment #sxsw #ranking #searchengineland'
- item  7 | score 0.677 | true Positive | 'Anyone at #SXSW know if the apple store has had a new shipment of iPads yet?'
- item  8 | score 0.725 | true Positive | 'Ï@mention Google to Launch Major New Social Network Called Circles, Possibly Today {link} #sxsw te dije wey @mention'
- item  9 | score 0.777 | true Positive | 'RT @mention RT @mention Google to Launch Major New Social Network Called Circles, Possibly Today {link} #sxsw #sxswi'
- item 10 | score 0.838 | true No Sentiment | 'RT @mention Rumors of an Apple store opening for #SXSW at 6th & Congress. All signs point to yes! {link}'
