import warnings
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")


def hours_until_danger(values, danger_level):
    smooth = values.ffill().rolling(4, min_periods=1).mean()
    forecast = ARIMA(smooth.values, order=(1, 1, 1), trend="t").fit().forecast(12)
    for step, value in enumerate(forecast, start=1):
        if value > danger_level:
            return step * 6
    return None
