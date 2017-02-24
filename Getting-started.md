## Installing Visual Studio 2015
SharpLearning requires visual studio to build and run.
You can download and install Visual Studio 2015 Community Edition from [here](https://www.microsoft.com/en-us/download/details.aspx?id=48146):

## Running the examples from SharpLearning.Examples
The quickest way of getting started with SharpLearning is to clone the examples repository: [SharpLearning.Examples](https://github.com/mdabros/SharpLearning.Examples).
This repository contains data and examples that shows how to use SharpLearning.

After cloning the repository open the solution file in visual studio. Browse to one of the examples using the solution explorer, place the cursor within the specific example to run and press (Ctrl+R, Ctrl+T) to run the example:
![](https://github.com/mdabros/SharpLearning/blob/master/wiki/images/SharpLearning.Examples.1.png)

## Including SharpLearning in a project
The recommended and easiest way of including SharpLearning in a project is to use [NuGet](https://nuget.org/profiles/mdabros/).

Search for "SharpLearning" in the nuget package manager from visual studio, then chose to install the packages you want to use. There are separate packages for each of the learner/model types, so it is possible to include only SharpLearning.RandomForest if this is the only learner of interest. There is an overview and description of the individual packages in the [readme](https://github.com/mdabros/SharpLearning/blob/master/README.md)

![](https://github.com/mdabros/SharpLearning/blob/master/wiki/images/sharplearning_nuget.PNG)





