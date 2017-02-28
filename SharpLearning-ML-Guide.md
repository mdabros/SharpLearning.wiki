## Introduction
This guide is an introduction on how to use SharpLearning for learning, evaluating and improving a machine learning model. The examples are made to illustrate how to use SharpLearning, but the overall concepts should also be applicable to other machine learning libraries.

This guide will use the [wine quality data set](http://archive.ics.uci.edu/ml/datasets/Wine+Quality), which is also included in [SharpLearning.Examples](https://github.com/mdabros/SharpLearning.Examples). The dataset can be used for both classification and regression. In this case, we will use the data to create a regression model for scoring the quality of white wine. The full code examples from this guide can be found in SharpLearning.Examples.

The guide will cover the following topics:
 * Importing/reading data from csv.
 * Splitting data into training/test for evaluating models.
 * Learning a simple model.
 * Improving the simple model by tuning hyperparameters.
 * Improving the model by using a more advanced machine learning a algorithms.

Notation
 * *Learner* - Machine learning algorithm.
 * *Model* - Machine learning model.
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

Since we want to learn a regression model from the wine quality data set, we will be using the RandomTrainingTestIndexSplitter:

```c#
// 30 % of the data is used for the test set. 
var splitter = new RandomTrainingTestIndexSplitter<double>(trainingPercentage: 0.7, seed: 24);

var trainingTestSplit = splitter.SplitSet(observations, targets);
var trainSet = trainingTestSplit.TrainingSet;
var testSet = trainingTestSplit.TestSet;
```
