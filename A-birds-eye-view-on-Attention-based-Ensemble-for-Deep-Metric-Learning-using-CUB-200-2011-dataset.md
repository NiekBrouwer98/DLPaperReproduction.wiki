In this article, we will elaborate on the paper [Attention-based Ensemble for Deep Metric Learning](https://arxiv.org/abs/1804.00382). This paper combines an excessive set of Deep Learning techniques to outperform other metric learning methods to achieve state-of-the-art performance in a variety of datasets. In this article, we are in particular interested in the ABE-8 performance on the CUB-200-2011 dataset. This dataset is made up of a variety of bird species.

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162009825-63c7b07c-bf25-4c34-b804-21699efadd17.png" />
</p>

## Problem description
Before breaking down the title of this paper, let us start by looking at the definition of a **feature embedding**. Feature embedding aims to learn a low-dimensional vector representation for each image to preserve the information in its features. The basic idea is then that if we feed two similar images into the network, the output of the function will be small, whereas two dissimilar images should produce results that are far apart from each other.

In breaking down the title, we start off by explaining 'deep metric learning. If you arrived at this post, you are probably familiar with deep learning, however, where does the 'metric' learning come from? 

In mathematics, a **metric** is a non-negative function d(**x**, **y**) between two points **x** and **y**.  This metric function can be seen as measuring the 'distance' between the two points  **x** and **y**, or similarly, measuring the similarity between image **x** and image **y**. This distance function is chosen before training.

If we call the feature embedding function **f()**, our goal is to obtain a feature embedding function such that when putting in two pictures of the same type, for instance, two pictures of a bird, the outputs of functions **f(x)**  and **f(y)** are close together, measured with distance metric d(). On the contrary, when putting two pictures of a different type, such as a bird and a car, the distance d() between **f(x)** and **f(y)** should be large, indicating the images are of a different type.
Deep Metric Learning attempt on using Neural Networks to learn this feature embeddings function **f()** in a way that reduces the distance d() between feature vectors corresponding to objects belonging to the same class and increases the distance between the feature vectors corresponding to different classes.

<p align="center">
  <img src="https://towardsdatascience.com/deep-metric-learning-76fa0a5a415f" />
</p>

### Making it even more difficult
In classifying the difference between a car and a bird, it is intuitive to think of a feature embedding function modeling features like wheels (high for cars, low for birds) and feathers (low for cars, high for birds), to distinguish between them. In this research we used the [CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) dataset, providing 11,788 bird images consisting of 200 classes. Now the feature embedding function becomes less intuitive, as obvious features such as 'having feathers' are not enough to distinguish between different bird species, but instead the type of features have to be distinguished. The solution to this problem comes from the 'ensemble' part of the title. Ensemble learning can be seen as a technique to train multiple learners to get a combined model, which performs better than individual models. The key to success in ensemble learning is  high performance for individual learners as well as diversity among learners. With diversity among learners, we hint at different learners picking up different embedding features, for instance combining one learner which is well suited to distinguishing birds based on their beak together with a learner which is well suited in distinguishing birds based on their feature size.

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