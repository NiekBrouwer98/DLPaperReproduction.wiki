In this blog post, we aim to reproduce parts of the paper [Attention-based Ensemble for Deep Metric Learning](https://arxiv.org/abs/1804.00382). In particular, we will attempt to reproduce the bird classification score using eight different head ensembles, which were shown by the authors to outperform ensembles using fewer heads. We will start by giving a description of the Deep Learning methodologies used in this paper. We will emphasize their essence in the light of feature learning and come to the final architecture. Finally, we pose the results we achieved, which were below the stated scores in the paper. before we kick off, will assume you are already familiar with multi-headed attention (MHA). If you are not yet familiar with MHA, we suggest reading [this excellent blog](https://d2l.ai/chapter_attention-mechanisms/multihead-attention.html).

## Why is this any difficult?
The goal of our study is to classify a picture of a bird in one of the two hundred available bird species categories at hand. In classifying an image as being either a bird or a cow, we could intuitively think of a neural network extracting relevant task-specific features such as wings or tails. In bird species classification, those features become less intuitive, especially when we do not have expert knowledge of the characteristics of birds. To overcome this difficulty, the authors of the paper combined an excessive set of Deep Learning techniques to come to an attention-based ensemble (ABE) learner using multiple heads. The reason of thought would then be that individual learners can focus their attention on extracting a very specific feature, after which we would combine all features at the end. In this article, we are in particular interested in reproducing the eight-headed ABE performance on the CUB-200-2011 bird classification dataset. The dataset is constructed to perform fine-grained visual categorization tasks and can be found [here](https://paperswithcode.com/dataset/cub-200-2011)

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162042463-ad878dd1-fd7c-48a2-863f-fa403d9f5ced.png" width="30%" height="30%"/>
</p>

## Let's fly through some terminology
To explain the method used, we will break down the three parts of the title: 
(1) Attention-based, (2) Ensemble and (3) Deep metric learning. 

As mentioned in the introduction, we assume you are familiar with attention-based learning. But what now is meant with metric learning? In mathematics, a **metric** is referred to as a non-negative function d(), measuring the 'distance' between two points. For points, x, y, and z, this metric function should satisfy the following three properties 

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163335990-ae3a5d22-8355-433f-8e8c-5ef6e827fe3d.png" />
</p>

Examples of metrics are for instance 

the Euclidean metric 

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162470950-5ff94754-2f36-45ba-82dc-a8906ce26104.png" />
</p>

or the Discrete metric
<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162471029-633fb2e3-9f65-4475-8133-62d19605f53a.png" />
</p>

A natural question that arises now, is how to measure the distance between images? This is where the embedding function comes in. The goal of deep metric learning is namely to find an embedding function f: X → Y, that maps samples x from a data space X to a feature embedding space Y. Here our data space X consists of the bird images. Our objective now is to an embedding function f such that f(x_i) and f(x_j) are closer in some metric d() if and only if x_i and x_j are semantically similar. The basic idea is then that if we feed two images of the same species to the embedding function, the outputs of the functions will be similar, measured using metric function d(). On the contrary, when two images of different bird species are fed to the embedding function, the outputs will be far apart, measured using the same metric function d().


<p align="center">
  <img src="https://miro.medium.com/max/1400/1*314bOHqAyFeX_IYSLsuxug.png" width="30%" height="30%" />
</p>

## Onto feature learning
In classifying the difference between a cow and a bird, it is intuitive to think of a feature embedding function modeling features like wheels (high for cars, low for birds) and feathers (low for cars, high for birds), to distinguish between the both of them. In this research we used the [CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) dataset, providing 11,788 bird images consisting of 200 classes. Now the feature embedding function becomes less intuitive, as obvious features such as 'having feathers' are not enough to distinguish between different bird species, but instead the type of features have to be distinguished. The solution to this problem comes from the 'ensemble' part of the title. Ensemble learning can be seen as a technique to train multiple learners to get a combined model, which performs better than individual models. The key to success in ensemble learning is high performance for individual learners as well as diversity among learners. With diversity among learners, we hint at different learners picking up different embedding features, for instance combining one learner which is well suited to distinguishing birds based on their beak together with a learner which is well suited in distinguishing birds based on their feature size.

Finally, for each of the individual metric learners, an Attention-based architecture is used. Each of the individual embedding functions will be called a learner. In the implementation to follow, we will be using 8 different learners for our attention-based ensemble, which the authors refer to as ABE-8. An example of ABE-3, using only three heads instead of eight, can be found in the figure below.

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/162010417-db245353-162e-4ffc-9fc8-c2518c442bf4.png" />
</p>

After having trained each of the eight embedding functions, the ensembled metric function is defined simply by the average over individual learners.

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163341765-814145cf-aab1-4532-8b66-c1872376297b.png" />
</p>

To take it one step further, an embedding function f() can be split up into two different functions s() and g(). Instead of one embedding function mapping from X → Y, we define a spatial feature extractor s: X → Z and a global feature extractor Z → Y. The combined embedding function, which can be seen in similair fashion as f(), will be denoted as b(). This embedding function will now be b(m) = g(s(x)), which would still be a mapping from X → Y. 

The thought behind splitting up the embedding function into multiple parts is that we can now look at a way to implement the method of multiple learners. For instance, we can choose multiple embedding functions b_m(s) by either taking different global embedding functions g_m(x) with the same spatial embedding function, resulting in embedding functions b_m(x) = g_m(s(x)), or we can choose to take different spatial embedding functions s_m(x) with the same global embedding function, resulting in embedding functions b_m(x) = g(s_m(x)). If we focus on the latter case, we would like each s_m to attend to another diverse aspect of the data x in X. 

Now we are comfortable with splitting up embedding functions, let's see how the authors split up their embedding functions. The authors choose to introduce another embedding function: Z → Z. The authors refer to this module as the attention module and made it each learner's unique module. This results in the final combined embedding function b_m being equal to

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163363397-8d6c9995-eb08-4892-9375-4aaf94786405.png" />
</p>

This full ensemble learner can visually be described as follows:

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163375704-9a0a99a2-721b-4f84-b48b-c0ee7d685622.png" />
</p>


During our reproduction study, the question was raised why the authors choose this specific setup for the combined embedding function. A satisfying answer was unfortunately not be found.

### How about loss?
Now that we have defined a feature embedding function for each individual learner

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163363397-8d6c9995-eb08-4892-9375-4aaf94786405.png" />
</p>

and a way to combine the individual embedding functions to come to a combined metric (where we can replace f_m by b_m)

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163341765-814145cf-aab1-4532-8b66-c1872376297b.png" />
</p>

it is time to take a look at the loss function. The used loss criterion is the sum of the contrastive loss and the divergence loss. Contrastive loss takes the output of the network for a positive example and calculates its distance to an example of the same class and contrasts that with the distance to negative examples. This means that the loss is low if positive samples are encoded to similar representations and negative examples are encoded very different. The regularized divergence term was constructed to encourages each learner to attend to the different part of the input image by increasing the distance between the points embedded by the input image. The loss will therefore become .

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163368779-5aee810f-8ddf-4277-8ff5-b2647d05a716.png" />
</p>

Where the first part sums over the performance of each individual learning, and the second part equals the regularizing term.

## Setup
Since pairs were constructed from the training dataset, the input sample size increased enormously. Due to computability limitations, it was not possible to train on the entire training set. Therefore it was decided to train on 5% of the data for 10 epochs. After each training epoch, the model was evaluated on a validation set with a similar size.


### Preprocessing
For preprocessing all training and testing images are scaled such that their longer side is 256, keeping the aspect ratio fixed, and padding the shorter side to get 256x256 images. During training, we used a random crop of 224x224. During testing, we use a center crop. 
For sampling mini-batches we first randomly sample 16 images and then add positive pairs for the first 8 images and negative pairs for the last 8 images, thus making the mini-batch size 32. In the paper of Kim et al., they use a mini-batch size of 64 but due to GPU memory limitations, we chose to use a mini-batch size of 32.

### GoogLeNet
The architecture is based on the GoogLeNet network. This architecture uses Inception modules that leverage feature detection at different scales through convolutions with different filters and reduced the computational cost of training an extensive network through dimensional reduction. The architecture was changed by introducing eight attention modules that all share a set of these inception layers (inception 4a to inception 4e). 

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163378007-dff4380d-6beb-42fc-82d8-aea6953734c2.png" />
</p>

## Implementation details
The code is structured in the following way. Trainmodel is the file which contains the main loop to train the model. First the model file is used to compose the structure of the network. In this file first an inception layer is made. Then the full network is made which makes use of the inception layer. The special thing here is that 5 inception layers (a4 until e4) are used for the attention across the eight attention heads.  The Sampler_excelfile is used to make the batches and do the preprocessing of the images. In this file the code is present to make the positive and negative pairs for the batches.  In the criterion file the loss is computed with the loss function. It returns a total loss which is the sum of both contrastive loss and divergent loss. After each training epoch the model is validated on a validation set. If the performance on this dataset improves the model is saved. 
In the TestModel file the trained model is used to evaluate the performance on an unseen test set. It returns performance in terms of Recall@K. 
To obtain a Recall@K score, the feature embedding for each of the test images is computed. Based on the obtained feature embeddings, the top K similar bird images (excluding the evaluated image) from the test set are retrieved. The recall at K score then equals 1 if at least one of the K retrieved images has the same label as the test image and 0 otherwise. To put it differently, if at least one of K images is of the same bird species, the Recall at K score equals 1.
To split the train and test images we split the dataset in two seperate folders. With the trainfolder containing the first 100 species of birds and the testfolder containing the second 100 species of the birds. 


## And what did we find?
To evaluate the correctness of the ensemble model, the authors calculates the Recall@K for K = 1, 2, 4, and 8. 

The original authors of the paper managed to obtain the following scores 

| Recall@1 | Recall@2  | Recall@4  | Recall@8 |
| --------------- | --------------- | --------------- | --------------- |
| 70.6          | 79.8          | 86.9 |  92.2 | 

We, on the other hand, obtained the following scores

| Recall@1 | Recall@2  | Recall@4  | Recall@8 |
| --------------- | --------------- | --------------- | --------------- |
| 37.0          | 40.72          | 45.56 |  51.28 | 

The poor results can be assigned to the fact we ran the experiment only on 5% of the training data for only 10 epochs. We performed the training experiment this way because we had access to only a tiny amount of GPU memory. This meant that we were only able to run the experiment for a single night on a basic student laptop and therefore were not able to reach top performance. 

Furthermore, the losses on the training and validation set indicate that we were strongly overfitting on this 5% training data.

<p align="center">
  <img src="https://user-images.githubusercontent.com/67121114/163378399-03d8e9fb-a4c8-4aee-be97-46a4f16218ff.png" />
</p>


## Final thoughts
We posed the problem of classifying different bird species. We saw that to solve this fine-grained visual categorization task, we need to go beyond the basics of Deep Learning and use an ensemble of individual diverging ensemble functions using deep metric learning. Although we, the authors of this blog post, started the journey of deep learning only two months ago, we are excited to see that we were able to come up with a sensible implementation for this demanding paper. We challenge everyone with a limited amount of Deep Learning knowledge to take up the same challenge and run into the same pitfalls as we did. We hope this blog post eases the road towards implementing a sensible replication of the paper and we are open to discussing the limitations of our work. May you be able to run our implementation for a longer amount of time on the full dataset, we are delighted to hear the results.













##### About us
Niek, Tibbe and Joost are first years master's students at the Delft University of technology. Niek and Joost pursue a degree in Computer Science and Tibbe Persues a degree in Robotics. As part of their introductory course in Deep Learning, they have replicated the attention-based ensemble model for deep metric learning paper by Kim et al.
