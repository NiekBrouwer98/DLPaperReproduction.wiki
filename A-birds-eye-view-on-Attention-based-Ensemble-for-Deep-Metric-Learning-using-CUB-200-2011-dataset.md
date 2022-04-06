In this article, we will elaborate on the paper [Attention-based Ensemble for Deep Metric Learning](https://arxiv.org/abs/1804.00382). This paper combines an excessive set of Deep Learning techniques to outperform other methods available at that time.

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162009825-63c7b07c-bf25-4c34-b804-21699efadd17.png" />
</p>

## Problem description
Before breaking down the title of this paper, let us start by looking at the definition of a feature embedding. Feature embedding aims to learn a low-dimensional vector representation for each instance to preserve the information in its features. The basic idea is then that if we feed two similar images into the network, the output will be fairly similar as well, whereas two dissimilar images should produce results that are far apart from each other.

In breaking down the title, we start of by explaining 'deep metric learning'. If you arrived at this post, you are probably familiar with deep learning, however where does the metric learning applies to? 
In mathematics, a metric is a non-negative function between two points **x** and **y**. Note that **x** and **y** can be multidimensional here. This metric function can be seen as measuring the 'distance' between the two points  **x** and **y**, or similairly, measuring the distance between image **x** and image **y**. If we call this metric function **g()**, our goal is to obtain a function such that when putting in two picture of a same type, for instance two pictures of a bird, the function **g()** provides us with a low distance, indicating that the images are similair, whereas when putting in a picture of a bird and a car, the function **g()** should output a large value, indicating the the images are of a different type.
Deep Metric Learning attempt on using Neural Networks to learn feature embeddings in a way that reduces the distance between feature vectors corresponding to objects belonging to the same class and increases the distance between the feature vectors corresponding to different classes.

### Making it even more difficult
In classifying the difference between a car and a bird, it is intuitive to think of a feature embedding function modeling features like wheels (high for cars, low for birds) and feathers (low for cars, high for birds), to distinguish the both of them. In this research however, we used the [CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) dataset, providing 11,788 bird images consisting of 200 classes. Now the feature embedding function become less intuitive, as obvious features such as 'having feathers' are not enough to distinghuish between different bird types, but instead the type of features have to be distinguished. The solution to this, comes from the 'ensemble' part of the title. Ensemble learning can be seen as a technique to train multiple learners to get a combined model, which performs better than indivual models. The keys to success in ensemble learning are high performance of individual learners as well as diversity among learners. With diversity among learners, we hint on different learners picking up different embedding features, for instance combining one learner which is well suited in distinguishing birds based on their beak and together with a learner which is well suited in distinguishing birds based on their feature size.

Finally, for each of the individual metric learners, an Attention-based architecture is used. This now finalizes breaking down each part of the title. For more information on the Attention mechanism, we suggest reading [this post](https://d2l.ai/chapter_attention-mechanisms/multihead-attention.html)
In attention-based learning, each individual learner is called a 'head'. In the implementation to follow, we will be using 8 different heads for our attention-based ensemble, which the authors refer to as ABE-8. 

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162010417-db245353-162e-4ffc-9fc8-c2518c442bf4.png" />
</p>




## Architecture
Each of the individual 8 embedding functions $ m \in M $ is now denoted as $B_m(x) = G(S(x) \dot A_m(S(x)))$

### Loss function
The loss is regularized using a divergence term, making sure the different heads are indeed different.

## Experiment

## Conclusion