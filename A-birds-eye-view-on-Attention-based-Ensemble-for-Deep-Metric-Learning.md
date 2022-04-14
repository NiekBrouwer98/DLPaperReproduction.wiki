In this blog post, we aim to reproduce parts of the paper [Attention-based Ensemble for Deep Metric Learning](https://arxiv.org/abs/1804.00382). In particular, we will attempt to reproduce the bird classification score using eight different head ensembles, which were shown by the authors to outperform ensembles using fewer heads. We will start by giving a description of the Deep Learning methodologies used in this paper. We will emphasize their essence in the light of feature learning and come to the final architecture. Finally, we pose the results we achieved, which were below the stated scores in the paper. before we kick off, will assume you are already familiar with multi-headed attention (MHA). If you are not yet familiar with MHA, we suggest reading [this excellent blog](https://d2l.ai/chapter_attention-mechanisms/multihead-attention.html).

## Why is this any difficult?
The goal of our study is to classify a picture of a bird in one of the two hundred available bird species categories at hand. In classifying an image as being either a bird or a cow, we could intuitively think of a neural network extracting relevant task-specific features such as wings or tails. In bird species classification, those features become less intuitive, especially when we do not have expert knowledge of the characteristics of birds. To overcome this difficulty, the authors of the paper combined an excessive set of Deep Learning techniques to come to an attention-based ensemble (ABE) learner using multiple heads. The reason of thought would then be that individual learners can focus their attention on extracting a very specific feature, after which we would combine all features at the end. In this article, we are in particular interested in reproducing the eight-headed ABE performance on the CUB-200-2011 bird classification dataset. The dataset is constructed to perform fine-grained visual categorization tasks and can be found [here](https://paperswithcode.com/dataset/cub-200-2011)

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162042463-ad878dd1-fd7c-48a2-863f-fa403d9f5ced.png" width="30%" height="30%"/>
</p>

## Let's fly through some terminology
To explain the method used, we will break down the three parts of the title: 
(1) Attention-based, (2) Ensemble and (3) Deep metric learning. 

As mentioned in the introduction, we assume you are familiar with attention-based learning. But what now is meant with metric learning? In mathematics, a **metric** is referred to as a non-negative function d() between two points. For points, x, y and z, this metric function should satisfy the following three properties
![image](https://user-images.githubusercontent.com/67121114/163335990-ae3a5d22-8355-433f-8e8c-5ef6e827fe3d.png)


This metric function can be seen as measuring the 'distance' between the two points  **y_i** and **y_j**. This distance function is chosen before training we are flexible in choosing a distance function ourself. To put some extra emphasize, we are not **learning** distance function, but **choose** this function. 
Examples of metrics are for instance 

the Euclidean metric 

![image](https://user-images.githubusercontent.com/67121114/162470950-5ff94754-2f36-45ba-82dc-a8906ce26104.png)

or the Discrete metric

![image](https://user-images.githubusercontent.com/67121114/162471029-633fb2e3-9f65-4475-8133-62d19605f53a.png)


Before elaborating on the three parts, let us start by looking at the definition of a **feature embedding**. Feature embedding aims to learn a low-dimensional vector representation for each image to preserve the information in its features. The basic idea is then that if we feed two similar images into the network, the output of the function will be small, whereas the result of two dissimilar images should be large. In measuring what 'small' and 'large' would be, the 'metric learning' part comes in.



If we call the feature embedding function **f()**, our goal is now to obtain a feature embedding function such that when putting in two pictures of the same class, the outputs of functions **f(x_i)**  and **f(x_j)** are close together, measured using our predefined distance metric d(). On the contrary, when putting in two pictures of a different class, the distance metric d() between **f(x_i)** and **f(x_j)** should be large, indicating the images are of a different type. Deep Metric Learning attempt on using Neural Networks to learn this feature embeddings function **f()** in a way that reduces the distance d() between feature vectors corresponding to objects belonging to the same class and increases the distance between the feature vectors corresponding to different classes.

<p align="center">
  <img src="https://miro.medium.com/max/1400/1*314bOHqAyFeX_IYSLsuxug.png" width="30%" height="30%" />
</p>

## Onto feature learning
In classifying the difference between a car and a bird, it is intuitive to think of a feature embedding function modeling features like wheels (high for cars, low for birds) and feathers (low for cars, high for birds), to distinguish between the both of them. In this research we used the [CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) dataset, providing 11,788 bird images consisting of 200 classes. Now the feature embedding function becomes less intuitive, as obvious features such as 'having feathers' are not enough to distinguish between different bird species, but instead the type of features have to be distinguished. The solution to this problem comes from the 'ensemble' part of the title. Ensemble learning can be seen as a technique to train multiple learners to get a combined model, which performs better than individual models. The key to success in ensemble learning is  high performance for individual learners as well as diversity among learners. With diversity among learners, we hint at different learners picking up different embedding features, for instance combining one learner which is well suited to distinguishing birds based on their beak together with a learner which is well suited in distinguishing birds based on their feature size.

Finally, for each of the individual metric learners, an Attention-based architecture is used. In attention-based learning, each individual learner is called a 'head'. In the implementation to follow, we will be using 8 different heads for our attention-based ensemble, which the authors refer to as ABE-8. An example of ABE-3, using only three heads instead of eight, can be found in the figure below.

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162010417-db245353-162e-4ffc-9fc8-c2518c442bf4.png" />
</p>

As you can see, the architecture also uses two shared parameter layers S and G. These two layers are referred to as the Spatial feature extractor and the Global feature embedding function. _Elaborate on workings of S() and G()_

### How about loss?
Now that we have defined a way to embed our images to a feature vector and calculate the metric distance between two vectors, it is time to define a loss function

Given we have trained eight different metric learners f_1(),...,f_8(), we can now define the ensemble metric learner d_{ensemble}, given by 
d_{ensemble}(f_1,...,f_8)(x_i, x_j) = \frac{1}{8}\sum_{m = i}^{8}d(f_m(x_i), f_m(x_j))


## Architecture
Each of the individual 8 embedding functions $ m \in M $ is now denoted as 
<img src="https://render.githubusercontent.com/render/math?math=B_m(x) = G(S(x) \dot A_m(S(x)))">

__elaborate on loss function and feature extractors__


## Experiment
_elaborate on python code_
## Conclusion