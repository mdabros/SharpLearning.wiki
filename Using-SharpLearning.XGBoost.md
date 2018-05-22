## Native dependency and disposable models
SharpLearning.XGBoost depends on the native gradient boosting library [xgboost](https://github.com/dmlc/xgboost).
This means that the models produced by the learners in SharpLearning.XGBoost has a native dependency and implements 
the `IDisposable` interface. So when using an XGBoost model, `RegressionXGBoostModel` or `ClassificationXGBoostModel`, make sure to call the `Dispose` or place the model in a using statement like shown below:

```csharp
var learner = new RegressionXGBoostLearner();

using (var model = learner.Learn(observations, targets))
{
    var predictions = model.Predict(observations);
}

```

The using statement is especially important if several models are learned in a loop, for instance when tuning hyperparameters. If the models are not disposed after each iteration, the previous models will not be collected, 
and the loop will leak memory.

If an XGBoost model is a member of another type, make sure to implement the `IDisposable` interface on the type, and call the dispose method on the model:

```csharp
public void Dispose()
{
    if (m_model != null)
    {
        m_model.Dispose();
    }
}
```

## Saving and loading models

## Training with GPU