## Introduction
This guide is an introduction on how to use SharpLearning for learning, evaluating and improving a machine learning model. The examples are made to illustrate how to use SharpLearning, but the overall concepts should also be applicable to other machine learning libraries.

This guide will use the [wine quality data set](http://archive.ics.uci.edu/ml/datasets/Wine+Quality), which is also included in [SharpLearning.Examples](https://github.com/mdabros/SharpLearning.Examples). The dataset can be used for both classification and regression. In this case, we will use the data to create a regression model for scoring the quality of white wine. The full code examples from this guide can be found in [SharpLearning.Examples](https://github.com/mdabros/SharpLearning.Examples/blob/master/src/Guides/MachineLearningGuide.cs).

The guide will cover the following topics:
 * Importing/reading data from csv.
 * Splitting data into training/test for evaluating models.
 * Learning a simple model.
 * Improving the simple model by tuning hyperparameters.
 * Improving the model by using more advanced machine learning a algorithms.

Notation
 * *Learner* - Machine learning algorithm.
 * *Model* - Machine learning model.
 * *Hyperparameters* - The parameters used to regulate the complexity of a machine learning model.
 * *Target(s)* - The value(s) we are trying to model, also known as the dependent variable. In some libraries this is called (y).
 * *Observation(s)* - Feature matrix, also known as the independent variables, contains all the information we have to describe the targets. In some libraries this is called (x).

## Importing/reading data from csv.
In SharpLearning, csv data can be read using the CsvParser located in the namespace SharpLearning.InputOutput.Csv. The parser takes as input a Func<TextReader>, which is a function returning a TextReader. The TextReader can be a StreamReader if we are reading from the filesystem, or a StringReader if we are reading from a string ressource. Below, the CsvParser is created using a StreamReader to read from the filesystem.

```c#
var parser = new CsvParser(() => new StreamReader("winequality-white.csv"));
```

the columns in the wine quality data set is separated by a ';', which is also the default separator in the CsvParser. However, this is easily changed if necesarry:

```c#
var parser = new CsvParser(() => new StreamReader("winequality-white.csv"), separator: ',');
```

After creating the CsvParser, reading the data is done using the EnumerateRows method. The method takes as input the header values of the columns we wish to read. For instance if we want to read the *quality* column from the dataset: 

```c#
var targets = parser.EnumerateRows("quality").ToF64Vector();
```

The EnumerateRows method can also take expressions as input. For instance if we want to read all columns except the *quality* column. This would correspond to all the variables we have availible for learning a model that can predict *quality*.

```c#
var observations = parser.EnumerateRows(c => c != "quality").ToF64Matrix();
```

Alternative, we would have to write all the column names by hand:

```c#
var observations = parser.EnumerateRows("fixed acidity","volatile acidity","citric acid",...).ToF64Matrix();
```

The methods ToF64Vector and ToF64Matrix, converts from CsvRows, which is the row representation the CsvParser uses, to double floating point format. ToF64Vector returns a double[] and ToF64Matrix returns a F64Matrix. There are corresponding methods to convert to string[] and StringMatrix in case further transforms has to be done before converting to double format.

Below, the full example of reading the wine quality data set can be seen:

```c#
var parser = new CsvParser(() => new StreamReader("winequality-white.csv"));
var targetName = "quality";

// read feature matrix
var observations = parser.EnumerateRows(c => c != targetName)
    .ToF64Matrix();

// read regression targets
var targets = parser.EnumerateRows(targetName)
    .ToF64Vector();
```

## Splitting data into training/test set.
When creating a machine learning model, it is important to know how well it generalizes to new data. Good generalization is what we are trying to achieve when creating a machine learning model. If tuned incorrectly, most machine learning algorithms are complex enough to overfit the training data, which results in poor generalization. The opposite situation, where a machine learning algorithm is too simple and underfits the data, can also happen. These two situations are usually referred to as the bias-variance tradeoff, where high bias corresponds to underfitting and high variance corresponds to overfitting.

In SharpLearning, splitting data into training/test is done using the TrainingTestIndexSplitters. There are various versions of these, corresponding to how the data should be distributed between the training and test set:

 * *NoShuffleTrainingTestIndexSplitter* - Keeps the data in the original order before splitting. 
 * *RandomTrainingTestIndexSplitter* - Randomly shuffles the data before splitting. Usually used for regression.
 * *StratifiedTrainingTestIndexSplitter* - Ensures that the distribution of unique target values are similar between training and test set. Usually used for classificatin.

Since we want to learn a regression model from the wine quality data set, we will be using the RandomTrainingTestIndexSplitter. Here we specify that we are going to use 70% of the data for the training set, which leaves 30% of the data for the test set.

```c#
// 30 % of the data is used for the test set. 
var splitter = new RandomTrainingTestIndexSplitter<double>(trainingPercentage: 0.7, seed: 24);

var trainingTestSplit = splitter.SplitSet(observations, targets);
var trainSet = trainingTestSplit.TrainingSet;
var testSet = trainingTestSplit.TestSet;
```

## Learning a simple model (RegressionDecisionTreeModel).
Now that we have read the data and have a training and test set available, we can start by applying a simple machine learning algorithm and measure how well it performs on the test set. 

Before we can evaluate the model, we have to decide how we want to measure the performance of the model. In SharpLearning, there are several different metrics available in the SharpLearning.Metrics project. A standard metric for evaluating a regression model is the [mean square error](https://en.wikipedia.org/wiki/Mean_squared_error). Since we are creating a regression model, this is the metric we are going to use.

The first machine learning algorithm we are going to try will be a RegressionDecisionTreeLaerner with default parameters:

```c#
// Create the learner and learn the model.
var learner = new RegressionDecisionTreeLearner();
var model = learner.Learn(trainSet.Observations, trainSet.Targets);

// predict the training and test set.
var trainPredictions = model.Predict(trainSet.Observations);
var testPredictions = model.Predict(testSet.Observations);

// create the metric
var metric = new MeanSquaredErrorRegressionMetric();
            
// measure the error on training and test set.
var trainError = metric.Error(trainSet.Targets, trainPredictions);
var testError = metric.Error(testSet.Targets, testPredictions);
```

We measure the error (mse) on both the training and test set:

| **Algorithm** | **Train Error** | **Test Error** |
|-----------------|---------------------|------------------|
| RegressionDecisionTreeLearner(default) | 0.0000 | 0.8415 |

As can bee seen, the training error is zero while the test error is relatively high. This is a sign that our RegressionDecisionTreeLearner might be overfitting the data.

The RegressionDecisionTreeLearner has several hyperparameters for controlling how complex the model can be. One of them is the maximum tree depth. This parameter controls the maximum allowed depth of the decision tree model, and thereby how many interactions between the input features the algorithm is allowed make.

Lets try to reduce the maximum tree depth to 10:

```c#
learner = new RegressionDecisionTreeLearner(maximumTreeDepth: 10);
```

We meaure the error again with the new hyperparameters: 

| **Algorithm** | **Train Error** | **Test Error** |
|-----------------|---------------------|------------------|
| RegressionDecisionTreeLearner(manually tuned) | 0.2681 | 0.6914 |

This made the training error higher, but reduced the test error from 0.8415 to 0.6914. Since our goal is to create a model that generalizes well to new data, this is a step in the right direction.

We could continue to manually tweak the maximum tree depth and see if we could get an even lower test error but a better alternative is to let an optimizer do the work for us.

## Tuning the hyperparameters of a RegressionDecisionTreeLearner
Manually tuning the hyperparameters of a machine learning algorithm can be a very time consuming task, especially when the number of hyperparameters starts to get large. Therefore it is preferable to use an optimizer and let the computer do the work.

In SharpLearning, there are several different optimizers in the SharpLearning.Optimizer project. For this problem we are going to the the RandomSearchOptimizer.

For evalauting each set of hyperparameters, using the optimizer, we are going to further split the training data into a training/validation set and leave our current test set out of the optimization. If we optimize directly on the error of our test, which we also use for measuring the final performance, we risk getting a positive bias on our final error estimate:

```c#
// Further split the training data to have a validation set to measure
// how well the model generalizes to unseen data during the optimization.
var validationSplit = new RandomTrainingTestIndexSplitter<double>(trainingPercentage: 0.7, seed: 24)
    .SplitSet(trainSet.Observations, trainSet.Targets);
```

The optimizer needs to know the bounds of the hyperparameters we are going to tune. In this case we are going to tune the maximum tree depth and the minimium split size for the RegressionDecisionTreeLearner:

```c#
// Parameter ranges for the optimizer 
var parameters = new double[][]
{
   new double[] { 1, 100 }, // maximumTreeDepth (min: 1, max: 100)
   new double[] { 1, 16 }, // minimumSplitSize (min: 1, max: 16)
};
```

The optimizer also needs an objective function, where we learn a candidate RegressionDecisionTreeModel using the current set of hyperparameters, and evaluates the performance using the validation set. Again, we are using the mean square error as metric. The objectibe function takes as input a double[] containing the candidate set of hyperparameters, and returns an OptimizerResult containing the validation error and the corresponding hyperparameters:

```c#
 // Define optimizer objective (function to minimize)
 Func<double[], OptimizerResult> minimize = p =>
 {
   // create the candidate learner using the current optimization parameters.
   var candidateLearner = new RegressionDecisionTreeLearner(maximumTreeDepth: (int)p[0], 
       minimumSplitSize: (int)p[1]);

   // learn the model on the validation training set.
   var candidateModel = candidateLearner.Learn(validationSplit.TrainingSet.Observations,
       validationSplit.TrainingSet.Targets);

   // measure the error on the validation test set.
   var validationPredictions = candidateModel.Predict(validationSplit.TestSet.Observations);
   var candidateError = metric.Error(validationSplit.TestSet.Targets, validationPredictions);

   return new OptimizerResult(p, candidateError);
};
```

When the objective function is defined, we can create and run the optimizer to find the best set of parameters. We are going to let the RandomSearhOptimizer run for 30 iterations and try out 30 sets of hyperparameters. The hyperparameters are sampled randomly within the bounds we defined earlier: 

```c#
// create optimizer
var optimizer = new RandomSearchOptimizer(parameters, iterations: 30, runParallel: true);

// find best hyperparameters
var result = optimizer.OptimizeBest(minimize);
var best = result.ParameterSet;
```

The optimizer finds the best set of hyperparamters to be:
 * **MaximumTreeDepth**: 6
 * **MinimumSplitSize**: 7

After the optimizer has found the best set of hyperparameters, measured on the validation set, we can create a learner using these parameters and learn a new RegressionDecisionTreeModel on the the full training set:

```c#
// create learner with found hyperparameters
var learner = new RegressionDecisionTreeLearner(maximumTreeDepth: (int)best[0], 
                minimumSplitSize: (int)best[1]);

// learn model with found hyperparameters
var model = learner.Learn(trainSet.Observations, trainSet.Targets);
```

The new set of hyperparameters further reduces the error on the test set, from 0.6914 to 0.5804:

| **Algorithm** | **Train Error** | **Test Error** |
|-----------------|---------------------|------------------|
| RegressionDecisionTreeLearner(optimizer) | 0.4544 | 0.5804 |

Now that we have tuned the hyperparameters of the RegressionDecisionTreeLearner, we are starting to approach the limits of this machine learning algorithm.

## Learning a RegressionRandomForestModel
Next, we are going to move to a more advanced machine learning algorithm, the RandomForest. A RandomForest combines many decision trees into a single ensemble model and uses the variation among the trees to make accurate predictions.  RandomForest is a very popular machine learning algorithm which, among many other applications, has been used in the [microsoft kinect](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/BodyPartRecognition.pdf). One of the reasons for its popularity is, that it usually performs very well with its default hyperparameters and seldom requires further tuning. This makes the algorithm easy to use over a wide variety of different problem domains without much expert knowledge.

Lets see if we can improve our wine quality model further by switching to a RegressionRandomForestLearner with default parameters:

```c#
// create learner with default parameters
var learner = new RegressionRandomForestLearner();
            
// learn model with found parameters
var model = learner.Learn(trainSet.Observations, trainSet.Targets);

// predict the training and test set.
var trainPredictions = model.Predict(trainSet.Observations);
var testPredictions = model.Predict(testSet.Observations);

// measure the error on training and test set.
var trainError = metric.Error(trainSet.Targets, trainPredictions);
var testError = metric.Error(testSet.Targets, testPredictions);
```

Again, we measure the error on the training and test set, and the test error is reduced further, from 0.5804 to 0.4030.
:

| **Algorithm** | **Train Error** | **Test Error** |
|-----------------|---------------------|------------------|
| RegressionRandomForestLearner(default) | 0.0518 | 0.4030 |

Compared with the RegressionDecisionTreeLearner combined with the RandomSearchOptimizer, using a RegressionRandomForestLearner with default parameters is both simpler and provides better results. However, the resulting model is larger and more complex.

Usually, a RegressionRandomForestLearner performs well with its default hyperparameters. But to see if we can improve further, we will try to optimize the hyperparamters using the RandomSearchOptimizer as we did with the simple model.

Since we are now tuning the paramters of a RegressionRandomForestLearner, we need to define a new set of bounds for the optimizer. Here we are going to tune the number of trees, the number of features pr. split in the trees, and the maximum depth of the trees:

```c#
var parameters = new double[][]
{
   new double[] { 100, 300 }, // trees (min: 100, max: 300)
   new double[] { 1, numberOfFeatures }, // featuresPrSplit (min: 1, max: numberOfFeatures)
   new double[] { 8, 100 }, // maximumTreeDepth (min: 8, max: 100)
};
```

Running the optimizer finds the following hyperparameter set:

 * **Trees**: 242
 * **featuresPrSplit**: 2 
 * **maximumTreeDepth**: 91

Measurering the error on the test set, only shows a very little improvement over the default paramters, 
From 0.4030 to 0.3995:

| **Algorithm** | **Train Error** | **Test Error** |
|-----------------|---------------------|------------------|
| RegressionRandomForestLearner(Optimizer) | 0.0511 | 0.3995 |


## Tuning the hyperparameters of a RegressionGradientBoostLearner
