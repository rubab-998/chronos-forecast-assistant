# Backtest results

Model: `amazon/chronos-bolt-small` vs seasonal-naive baseline, 3 rolling windows per dataset.

| dataset                |   points |   horizon |   windows |   Chronos MAE |   Naive MAE |   MAE reduction % |   Chronos MAPE % |   Naive MAPE % |   80% interval coverage % |
|:-----------------------|---------:|----------:|----------:|--------------:|------------:|------------------:|-----------------:|---------------:|--------------------------:|
| air_passengers         |      144 |        12 |         3 |         21.55 |       35.92 |              40   |              5.2 |            8.1 |                      80.6 |
| daily_min_temperatures |     3650 |        28 |         3 |          2.07 |        2.54 |              18.5 |             16.5 |           19.9 |                      79.8 |
| monthly_car_sales      |      108 |        12 |         3 |       2128.89 |     1461.72 |             -45.6 |             13.1 |            8.4 |                      58.3 |
